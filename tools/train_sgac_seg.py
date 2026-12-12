"""End-to-End SGAC-Seg: SGAC-Net Single-Branch Structural Encoder + Single-Date 512px Output Head.

100% end-to-end from raw 512x512 RGB (ZERO pre-exported pack overfitting, 100% apples-to-apples
with DINOv3-PlainSeg & all 6 public single-date SOTA baselines on train=3,527 / val=1,123 / sealed_test=980!).

Components inherited directly from SGAC-Net:
  1. Shared DINOv3 ViT-L/16 SAT-493M multi-layer FPN + high-res RGB edge stem (DINOv3WallEncoder)
  2. Auxiliary tangent orientation supervision (cos 2theta, sin 2theta) on 128x128 wall ribbons
  3. SGACSingleDateHead: 32x32 global self-attention + multi-scale strip refinement +
     11x11 season-decoupled flank radiometric contrast + crisp 256->512 RGB skip output head!
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.wall_backbone import DINOv3WallEncoder  # noqa: E402
from train_stage1_wall import compute_wall_orientation_128  # noqa: E402
from single_wall_bench import (  # noqa: E402
    DATA_ROOT, OUT_BASE, DINOV3_DIR, HFDEPS_DIR,
    SGACSingleDateHead, collect_unique_views, eval_single_wall, masked_bce_dice, seed_all,
)
from sgac_net.models.sgac_net import ConvGN  # noqa: E402


class SingleWallOrientRGBDataset(Dataset):
    """Exact same SingleWallRGBDataset + on-the-fly tangent orientation target (for SGAC-Seg multi-task loss)."""
    def __init__(self, items: list, augment: bool = False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        rgb = np.asarray(Image.open(it["rgb_path"]).convert("RGB"), dtype=np.uint8)
        with np.load(it["aux_path"]) as z:
            w = z[it["wall_key"]].astype(np.uint8)

        ori, omask = compute_wall_orientation_128(w) if self.augment else (np.zeros((2, 128, 128), np.float32), np.zeros((128, 128), np.float32))

        if self.augment:
            k = random.randint(0, 3)
            if k:
                rgb = np.rot90(rgb, k); w = np.rot90(w, k)
                ori = np.rot90(ori, k, axes=(1, 2)); omask = np.rot90(omask, k)
                if k % 2 == 1:
                    ori = -ori
            if random.random() < 0.5:
                rgb = rgb[:, ::-1]; w = w[:, ::-1]
                ori = ori[:, :, ::-1].copy(); ori[1] = -ori[1]
                omask = omask[:, ::-1]
            if random.random() < 0.5:
                rgb = rgb[::-1, :]; w = w[::-1, :]
                ori = ori[:, ::-1, :].copy(); ori[1] = -ori[1]
                omask = omask[::-1, :]
            rgb = np.ascontiguousarray(rgb); w = np.ascontiguousarray(w)
            ori = np.ascontiguousarray(ori); omask = np.ascontiguousarray(omask)

            rf = rgb.astype(np.float32) / 255.0
            gain = np.random.uniform(0.80, 1.22, size=(1, 1, 3)).astype(np.float32)
            bias = np.random.uniform(-0.07, 0.07, size=(1, 1, 3)).astype(np.float32)
            gamma = float(np.random.uniform(0.85, 1.18))
            rf = np.clip(np.clip(rf, 1e-4, 1.0) ** gamma * gain + bias, 0.0, 1.0)
        else:
            rf = rgb.astype(np.float32) / 255.0

        fg = (w == 1).astype(np.float32)
        valid = (w != 255).astype(np.float32)
        return (
            torch.from_numpy(rf.transpose(2, 0, 1).copy()),
            torch.from_numpy(fg[None].copy()),
            torch.from_numpy(valid[None].copy()),
            torch.from_numpy(ori.copy()),
            torch.from_numpy(omask[None].copy()),
            idx,
        )


class _StripConvGN(nn.Module):
    """GroupNorm multi-directional Strip Convolution Module (100% BN-free for stable EMA & small batches)."""
    def __init__(self, c: int, k: int = 9):
        super().__init__()
        ch = c // 4
        self.p1 = ConvGN(c, ch, 1, 1)
        self.p2 = ConvGN(c, ch, 1, 1)
        self.p3 = ConvGN(c, ch, 1, 1)
        self.p4 = ConvGN(c, ch, 1, 1)
        self.c_h = nn.Conv2d(ch, ch, (1, k), padding=(0, k // 2), bias=False)
        self.c_v = nn.Conv2d(ch, ch, (k, 1), padding=(k // 2, 0), bias=False)
        self.c_d1 = nn.Conv2d(ch, ch, 3, padding=2, dilation=2, bias=False)
        self.c_d2 = nn.Conv2d(ch, ch, 3, padding=4, dilation=4, bias=False)
        self.fuse = ConvGN(c, c, 1, 1)

    def forward(self, x):
        y = torch.cat([self.c_h(self.p1(x)), self.c_v(self.p2(x)), self.c_d1(self.p3(x)), self.c_d2(self.p4(x))], dim=1)
        return x + self.fuse(y)


class SGACSegEndToEnd(nn.Module):
    def __init__(self, unfreeze_last_n: int = 6):
        super().__init__()
        self.encoder = DINOv3WallEncoder(DINOV3_DIR, HFDEPS_DIR, unfreeze_last_n=unfreeze_last_n)
        self.head = SGACSingleDateHead(sem_dim=128, f_dim=64)
        # Replace BN-based strip module in dec64/dec128 with 100% BN-free GroupNorm strip module!
        self.head.dec64[2] = _StripConvGN(128, 9)
        self.head.dec128[2] = _StripConvGN(96, 9)

    def forward(self, rgb):
        enc = self.encoder(rgb)
        st = torch.sigmoid(enc["wall_logit"])
        l512, l128 = self.head(enc["sem"], enc["f"], st, enc["orient_xy"], rgb)
        return {
            "logit_512": l512,
            "logit_128": l128,
            "wall_logit_256": enc["wall_logit"],
            "orient_xy": enc["orient_xy"],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    args = ap.parse_args()

    seed_all(42)
    splits = collect_unique_views(DATA_ROOT)
    out_dir = OUT_BASE / "sgac_seg_e2e"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_l = DataLoader(SingleWallOrientRGBDataset(splits["train"], True), batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_l = DataLoader(SingleWallOrientRGBDataset(splits["val"], False), batch_size=args.bs, shuffle=False, num_workers=2, pin_memory=True)
    te_l = DataLoader(SingleWallOrientRGBDataset(splits["sealed_test"], False), batch_size=args.bs, shuffle=False, num_workers=2, pin_memory=True)

    model = SGACSegEndToEnd(unfreeze_last_n=6).cuda()
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    vit_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" in n]
    hd_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" not in n]
    opt = torch.optim.AdamW([{"params": vit_p, "lr": 3e-5}, {"params": hd_p, "lr": 3e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * math.ceil(len(tr_l) / args.accum), eta_min=1e-6)
    print(f"[SINGLE sgac_seg_e2e] trainable_params={n_train:.2f}M bs={args.bs}x{args.accum} epochs={args.epochs}", flush=True)

    @torch.inference_mode()
    def _pred_all(net, loader, n_tot, use_tta=False):
        net.eval()
        out = [None] * n_tot
        for x, _, _, _, _, idxs in loader:
            x = x.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                pr = torch.sigmoid(net(x)["logit_512"].float())[:, 0]
                if use_tta:
                    pr2 = torch.flip(torch.sigmoid(net(torch.flip(x, [-1]))["logit_512"].float())[:, 0], [-1])
                    pr = 0.5 * (pr + pr2)
            p_np = pr.cpu().numpy().astype(np.float16)
            for j, ii in enumerate(idxs.tolist()):
                out[ii] = p_np[j]
        return out

    best_f1 = -1.0; best_ep = 0; t0 = time.time(); step = 0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad(set_to_none=True); n_b = len(tr_l)
        for i, (x, fg, val, ori, om, _) in enumerate(tr_l):
            x, fg, val = x.cuda(non_blocking=True), fg.cuda(non_blocking=True), val.cuda(non_blocking=True)
            ori, om = ori.cuda(non_blocking=True), om.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                o = model(x)
            l512 = masked_bce_dice(o["logit_512"], fg, val, pos_w=4.0)
            l256 = masked_bce_dice(o["wall_logit_256"], fg, val, pos_w=3.5)
            l128 = masked_bce_dice(o["logit_128"], fg, val, pos_w=4.0)
            l_ori = ((1.0 - (o["orient_xy"].float() * ori).sum(dim=1, keepdim=True)) * om).sum() / om.sum().clamp_min(1.0)
            loss = (l512 + 0.35 * l256 + 0.25 * l128 + 0.25 * l_ori) / args.accum
            loss.backward()
            if (i + 1) % args.accum == 0 or (i + 1) == n_b:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                d_ema = min(0.99, step / (step + 15.0))
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d_ema).add_(pm, alpha=1.0 - d_ema)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)

        if (ep + 1) in (4, 8, 12, 15, args.epochs):
            ema.eval(); tp = fp = fn = 0
            with torch.inference_mode():
                for x, fg, val, _, _, _ in va_l:
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        pr = (torch.sigmoid(ema(x.cuda(non_blocking=True))["logit_512"].float()) >= 0.5).cpu()
                    v = val > 0.5; g = (fg > 0.5) & v; p_ = pr & v
                    tp += int((p_ & g).sum()); fp += int((p_ & ~g).sum()); fn += int(((~p_) & g).sum())
            f1 = 200.0 * tp / max(2 * tp + fp + fn, 1); iou = 100.0 * tp / max(tp + fp + fn, 1)
            is_best = f1 > best_f1
            if is_best:
                best_f1, best_ep = f1, ep + 1
                torch.save(ema.state_dict(), out_dir / "best.pt")
            print(f"[SINGLE sgac_seg_e2e] Ep {ep+1:02d}/{args.epochs} ({time.time()-t0:4.0f}s) | VAL@0.5 pix F1={f1:.2f}% IoU={iou:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    ema.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    pv = _pred_all(ema, va_l, len(splits["val"]), use_tta=True)
    pt = _pred_all(ema, te_l, len(splits["sealed_test"]), use_tta=True)

    best_thr, best_vf1 = 0.5, -1.0
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
        f1 = eval_single_wall(pv, splits["val"], thr=thr)["pixel"]["F1"]
        if f1 > best_vf1:
            best_vf1, best_thr = f1, thr
    mv = eval_single_wall(pv, splits["val"], thr=best_thr)
    mt = eval_single_wall(pt, splits["sealed_test"], thr=best_thr)
    mt50 = eval_single_wall(pt, splits["sealed_test"], thr=0.50)
    rep = {
        "model": "sgac_seg_e2e", "params_M": round(n_train, 2), "best_epoch": best_ep, "thr": best_thr,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "val": mv, "sealed_test": mt, "sealed_test_at050": mt50,
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[SINGLE sgac_seg_e2e] FINAL (thr={best_thr:.2f}) | TEST pix P={mt['pixel']['P']:.2f}% R={mt['pixel']['R']:.2f}% F1={mt['pixel']['F1']:.2f}% IoU={mt['pixel']['IoU']:.2f}% | cl F1@2m={mt['cl_2m']['F1']:.2f}% F1@5m={mt['cl_5m']['F1']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
