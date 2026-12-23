"""Same-Backbone Control (`DINOv3-SiamUNet`) on WRCD-Unaligned and Native WRCD.

Uses the exact same Stage-1 road view pack (`$SGAC_OUT_WRCD/stage1_road/view_pack`)
exported by `tools/train_wrcd.py --stage enc` and evaluates both pixel metrics
(P, R, F1, IoU) and 5 m / 2 m centerline metrics on the official WRCD test split.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.sgac_net import ConvGN, ResGN  # noqa: E402
from train_wrcd import (  # noqa: E402
    OUT_BASE,
    WRCD_DIR,
    WRCDPairDataset,
    _load_list,
    eval_wrcd_metrics,
)


class DINOv3SiamUNet512(nn.Module):
    """Same-backbone 512x512 Siamese-UNet pixel-difference baseline on WRCD."""

    def __init__(self, sem_dim: int = 128, f_dim: int = 64):
        super().__init__()
        self.enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
        self.enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
        self.enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))
        self.bot = nn.Sequential(ConvGN(160 * 3, 160, 3, 1), ResGN(160))
        self.dec64 = nn.Sequential(ConvGN(160 + 96 * 3, 96, 3, 1), ResGN(96))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 3, 64, 3, 1), ResGN(64))
        self.up256 = nn.Sequential(ConvGN(64, 48, 3, 1), ResGN(48))
        self.up512 = nn.Sequential(ConvGN(48, 32, 3, 1), ResGN(32))
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, sem_a, sem_b, f_a, f_b, ra, rb):
        ra128, rb128 = F.avg_pool2d(ra, 2), F.avg_pool2d(rb, 2)
        e128_a = self.enc128(torch.cat([f_a, ra128], 1))
        e128_b = self.enc128(torch.cat([f_b, rb128], 1))
        e64_a = self.enc64(e128_a)
        e64_b = self.enc64(e128_b)
        e32_a = self.enc32(
            torch.cat([e64_a, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], 1)
        )
        e32_b = self.enc32(
            torch.cat([e64_b, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], 1)
        )
        b32 = self.bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], 1))
        d64 = self.dec64(
            torch.cat(
                [F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()],
                1,
            )
        )
        d128 = self.dec128(
            torch.cat(
                [F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()],
                1,
            )
        )
        h256 = self.up256(F.interpolate(d128, (256, 256), mode="bilinear", align_corners=False))
        return self.head(self.up512(F.interpolate(h256, (512, 512), mode="bilinear", align_corners=False)))


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_one(unaligned: bool, args):
    seed_all(args.seed)
    tag = f"dinov3_siamunet_{'unaligned' if unaligned else 'aligned'}"
    out_dir = args.out_base / "baselines" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = args.pack_dir if args.pack_dir is not None else (args.out_base / "stage1_road" / "view_pack")

    tr_n = _load_list(args.data_dir / "list" / "train_fit.txt")
    va_n = _load_list(args.data_dir / "list" / "train_val.txt")
    te_n = _load_list(args.data_dir / "list" / "test.txt")

    tr_ds = WRCDPairDataset(tr_n, args.data_dir, pack_dir, unaligned, True)
    va_ds = WRCDPairDataset(va_n, args.data_dir, pack_dir, unaligned, False)
    te_ds = WRCDPairDataset(te_n, args.data_dir, pack_dir, unaligned, False)
    sampler = WeightedRandomSampler([2.0 if p else 1.0 for p in tr_ds.pos_flags], len(tr_ds), replacement=True)
    tr_l = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    va_l = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_l = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = DINOv3SiamUNet512().cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_l), eta_min=1e-6)
    print(f"[{tag}] params={n_params:.2f}M | epochs={args.epochs} | seed={args.seed}", flush=True)

    @torch.inference_mode()
    def _pred(loader):
        model.eval()
        res = {}
        for b in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.sigmoid(
                    model(
                        b["sem_a"].cuda(), b["sem_b"].cuda(),
                        b["f_a"].cuda(), b["f_b"].cuda(),
                        b["ra"].cuda(), b["rb"].cuda(),
                    ).float()
                )[:, 0].cpu().numpy()
            for j, fn in enumerate(b["fn"]):
                res[fn] = pr[j]
        return res

    best_f1 = -1.0
    best_ep = 0
    for ep in range(args.epochs):
        model.train()
        for b in tr_l:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(
                    b["sem_a"].cuda(), b["sem_b"].cuda(),
                    b["f_a"].cuda(), b["f_b"].cuda(),
                    b["ra"].cuda(), b["rb"].cuda(),
                )
            t = b["y_any"].cuda().float()
            w = 1.0 + 9.0 * t
            bce = (F.binary_cross_entropy_with_logits(lg.float(), t, reduction="none") * w).sum() / w.sum()
            pr = torch.sigmoid(lg.float())
            dice = 1.0 - (2.0 * (pr * t).sum() + 1.0) / (pr.sum() + t.sum() + 1.0)
            (bce + dice).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if (ep + 1) in (10, 20, args.epochs):
            f1 = eval_wrcd_metrics(_pred(va_l), va_n, args.data_dir, 0.5)["pixel"]["F1"]
            if f1 > best_f1:
                best_f1, best_ep = f1, ep + 1
                torch.save(model.state_dict(), out_dir / "best.pt")
            print(f"[{tag}] Ep {ep+1:02d}/{args.epochs} val pix F1={f1:.2f}% best={best_f1:.2f}%@{best_ep}", flush=True)

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    pv, pt = _pred(va_l), _pred(te_l)
    best_thr, bf = 0.5, -1.0
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        f1 = eval_wrcd_metrics(pv, va_n, args.data_dir, thr)["pixel"]["F1"]
        if f1 > bf:
            bf, best_thr = f1, thr
    rep = {
        "model": tag,
        "params_M": round(n_params, 2),
        "seed": args.seed,
        "best_epoch": best_ep,
        "thr": best_thr,
        "val": eval_wrcd_metrics(pv, va_n, args.data_dir, best_thr),
        "test": eval_wrcd_metrics(pt, te_n, args.data_dir, best_thr),
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    t = rep["test"]
    print(
        f"[{tag}] FINAL (thr={best_thr:.2f}) | TEST pix P={t['pixel']['P']:.2f}% R={t['pixel']['R']:.2f}% "
        f"F1={t['pixel']['F1']:.2f}% IoU={t['pixel']['IoU']:.2f}% | cl F1@5m={t['centerline_5m']['F1']:.2f}% "
        f"| UT-FAR={t['neg_alarms']['rate_pct']:.2f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Train same-backbone DINOv3-SiamUNet control on WRCD-Unaligned and Native WRCD.")
    ap.add_argument("--mode", choices=["unaligned", "aligned", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_dir", type=Path, default=WRCD_DIR)
    ap.add_argument("--out_base", type=Path, default=OUT_BASE)
    ap.add_argument("--pack_dir", type=Path, default=None, help="Optional override for Stage-1 road view_pack directory.")
    args = ap.parse_args()

    if args.mode in ("unaligned", "all"):
        run_one(True, args)
    if args.mode in ("aligned", "all"):
        run_one(False, args)


if __name__ == "__main__":
    main()
