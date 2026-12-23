"""Unified End-to-End SGAC-Net on S2Looking (Real Native Off-Nadir Satellite Building CD).

Demonstrates 100% architecture generality WITHOUT GT flow and WITHOUT single-date building masks:
  - Encoder: Shared `DINOv3WallEncoder` (official DINOv3 ViT-L/16 SAT-493M, top 4 ViT blocks unfrozen)
  - DS-Align: Pure SELF-SUPERVISED alignment via unchanged semantic/fine feature cosine consistency
    + bidirectional flow cycle consistency + spatial smoothness TV (ZERO GT flow labels!)
  - DA-Match: Direction-Asymmetric change decoding mapped 1-to-1 onto S2Looking's native
    `label1` (later-epoch newly built, 67.5%) and `label2` (earlier-epoch demolished, 32.5%) + `label` (union)!
  - Also supports `--arch dinov3_ctrl` (exact same DINOv3 SAT-493M encoder + plain Siamese-UNet)
    for rigorous same-backbone ablation on S2Looking!

Evaluates cleanly on official S2Looking `val (500 x 1024x1024)` & `test (1000 x 1024x1024)`
via exact 2x2 non-overlapping 512x512 tiling -> global pixel P / R / F1 / IoU.
"""
import os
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
from sgac_net.models.sgac_net import SGACNet, ConvGN, ResGN, warp_b_from_a  # noqa: E402


S2_ROOT = Path(os.environ.get("SGAC_S2LOOKING_ROOT", "./data/S2Looking"))
OUT_BASE = Path(os.environ.get("SGAC_OUT_S2LOOKING", "./outputs/s2looking"))
DINOV3_DIR = os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m")
HFDEPS_DIR = os.environ.get("SGAC_HFDEPS_DIR", "")


class S2LookingTrainDataset(Dataset):
    """Official S2Looking train (3,500 x 1024x1024) with foreground-aware 512x512 random crops."""
    def __init__(self, root: Path, crop_size: int = 512, crops_per_epoch: int = 7000):
        self.root = root / "train"
        self.names = sorted(p.name for p in (self.root / "Image1").glob("*.png"))
        self.crop_size = crop_size
        self.crops_per_epoch = crops_per_epoch

    def __len__(self):
        return self.crops_per_epoch

    def __getitem__(self, idx):
        fn = self.names[idx % len(self.names)]
        im1 = np.asarray(Image.open(self.root / "Image1" / fn).convert("RGB"), dtype=np.uint8)
        im2 = np.asarray(Image.open(self.root / "Image2" / fn).convert("RGB"), dtype=np.uint8)
        lbl = (np.asarray(Image.open(self.root / "label" / fn)) > 127).astype(np.uint8)
        l1 = (np.asarray(Image.open(self.root / "label1" / fn)).max(axis=-1) > 127).astype(np.uint8)
        l2 = (np.asarray(Image.open(self.root / "label2" / fn)).max(axis=-1) > 127).astype(np.uint8)

        H, W = lbl.shape
        cs = self.crop_size
        # 65% foreground-centered crop when changes exist, 35% uniform random crop
        if random.random() < 0.65 and lbl.any():
            ys, xs = np.where(lbl > 0)
            k = random.randint(0, len(ys) - 1)
            cy = int(ys[k]) + random.randint(-cs // 3, cs // 3)
            cx = int(xs[k]) + random.randint(-cs // 3, cs // 3)
            y0 = max(0, min(H - cs, cy - cs // 2))
            x0 = max(0, min(W - cs, cx - cs // 2))
        else:
            y0 = random.randint(0, H - cs)
            x0 = random.randint(0, W - cs)

        a = im1[y0:y0 + cs, x0:x0 + cs]
        b = im2[y0:y0 + cs, x0:x0 + cs]
        y = lbl[y0:y0 + cs, x0:x0 + cs]
        y1 = l1[y0:y0 + cs, x0:x0 + cs]
        y2 = l2[y0:y0 + cs, x0:x0 + cs]

        k = random.randint(0, 3)
        if k:
            a = np.rot90(a, k); b = np.rot90(b, k)
            y = np.rot90(y, k); y1 = np.rot90(y1, k); y2 = np.rot90(y2, k)
        if random.random() < 0.5:
            a = a[:, ::-1]; b = b[:, ::-1]
            y = y[:, ::-1]; y1 = y1[:, ::-1]; y2 = y2[:, ::-1]

        a = np.ascontiguousarray(a); b = np.ascontiguousarray(b)
        y = np.ascontiguousarray(y); y1 = np.ascontiguousarray(y1); y2 = np.ascontiguousarray(y2)

        has1 = y1.sum() > 16; has2 = y2.sum() > 16
        sc = 3 if (has1 and has2) else (1 if has1 else (2 if has2 else (2 if y.sum() > 16 else 0)))
        return (
            torch.from_numpy(a).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(b).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(y[None].astype(np.float32)),
            torch.from_numpy(y1[None].astype(np.float32)),
            torch.from_numpy(y2[None].astype(np.float32)),
            torch.tensor(sc, dtype=torch.long),
        )


class S2LookingFullDataset(Dataset):
    """Exact 2x2 non-overlapping 512x512 tiles of full 1024x1024 val/test images."""
    def __init__(self, root: Path, split: str):
        self.root = root / split
        self.names = sorted(p.name for p in (self.root / "Image1").glob("*.png"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        fn = self.names[idx]
        im1 = np.asarray(Image.open(self.root / "Image1" / fn).convert("RGB"), dtype=np.uint8)
        im2 = np.asarray(Image.open(self.root / "Image2" / fn).convert("RGB"), dtype=np.uint8)
        lbl = (np.asarray(Image.open(self.root / "label" / fn)) > 127).astype(np.uint8)
        t1 = np.stack([im1[:512, :512], im1[:512, 512:], im1[512:, :512], im1[512:, 512:]], axis=0)
        t2 = np.stack([im2[:512, :512], im2[:512, 512:], im2[512:, :512], im2[512:, 512:]], axis=0)
        return (
            torch.from_numpy(t1).permute(0, 3, 1, 2).float() / 255.0,
            torch.from_numpy(t2).permute(0, 3, 1, 2).float() / 255.0,
            torch.from_numpy(lbl),
            fn,
        )


class PlainDINOv3SiamUNet512(nn.Module):
    """Same-backbone control on S2Looking: exact same DINOv3 SAT-493M encoder + plain Siamese-UNet."""
    def __init__(self, sem_dim=128, f_dim=64):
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

    def forward(self, sem_a, sem_b, f_a, f_b, rgb_a, rgb_b):
        ra = F.avg_pool2d(rgb_a, 2); rb = F.avg_pool2d(rgb_b, 2)
        e128_a = self.enc128(torch.cat([f_a, ra], dim=1)); e128_b = self.enc128(torch.cat([f_b, rb], dim=1))
        e64_a = self.enc64(e128_a); e64_b = self.enc64(e128_b)
        e32_a = self.enc32(torch.cat([e64_a, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        e32_b = self.enc32(torch.cat([e64_b, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        b32 = self.bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], dim=1))
        d64 = self.dec64(torch.cat([F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()], dim=1))
        d128 = self.dec128(torch.cat([F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()], dim=1))
        h256 = self.up256(F.interpolate(d128, (256, 256), mode="bilinear", align_corners=False))
        h512 = self.up512(F.interpolate(h256, (512, 512), mode="bilinear", align_corners=False))
        return {"logit_any_512": self.head(h512)}


class EndToEndS2Model(nn.Module):
    def __init__(self, arch: str = "sgac", unfreeze_last_n: int = 4, use_aligner: bool = True):
        super().__init__()
        self.arch = arch
        self.encoder = DINOv3WallEncoder(DINOV3_DIR, HFDEPS_DIR, unfreeze_last_n=unfreeze_last_n)
        if arch == "sgac":
            self.decoder = SGACNet(sem_dim=128, f_dim=64, out_res=512, use_aligner=use_aligner, max_persp_px=16.0, max_fine_px=8.0)
            # Zero-GT-flow identity-anchored initialization: starts near identity and smoothly opens as self-supervised alignment converges!
            nn.init.constant_(self.decoder.flow_gate_logit, -4.5)
        else:
            self.decoder = PlainDINOv3SiamUNet512(sem_dim=128, f_dim=64)

    def forward(self, im1, im2, detach_flow: bool = False):
        # Run shared encoder on stacked batch [im1; im2]
        B = im1.shape[0]
        enc = self.encoder(torch.cat([im1, im2], dim=0))
        sem_a, sem_b = enc["sem"][:B], enc["sem"][B:]
        f_a, f_b = enc["f"][:B], enc["f"][B:]
        sa = torch.sigmoid(enc["wall_logit"][:B])
        sb = torch.sigmoid(enc["wall_logit"][B:])
        oa, ob = enc["orient_xy"][:B], enc["orient_xy"][B:]
        ra = F.avg_pool2d(im1, 2)
        rb = F.avg_pool2d(im2, 2)

        if self.arch == "sgac":
            out = self.decoder(sem_a, sem_b, f_a, f_b, sa, sb, oa, ob, ra, rb, detach_flow=detach_flow)
            out["sem_a"] = sem_a; out["sem_b"] = sem_b
            out["f_a"] = f_a; out["f_b"] = f_b
            out["sa_logit"] = enc["wall_logit"][:B]; out["sb_logit"] = enc["wall_logit"][B:]
            return out
        return self.decoder(sem_a, sem_b, f_a, f_b, ra, rb)


def _bce_dice(logit, target, pos_boost=4.0):
    t = target.float()
    if logit.shape[-2:] != t.shape[-2:]:
        t = F.interpolate(t, size=logit.shape[-2:], mode="area")
    w = 1.0 + pos_boost * (t > 0.1).float()
    l_bce = (F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
    pr = torch.sigmoid(logit.float())
    l_dice = 1.0 - (2.0 * (pr * t).sum() + 1.0) / (pr.sum() + t.sum() + 1.0)
    return l_bce + l_dice


@torch.inference_mode()
def evaluate_s2(model, loader, thrs=(0.35, 0.45, 0.50, 0.55, 0.65), use_tta: bool = False):
    model.eval()
    stats = {thr: [0, 0, 0] for thr in thrs}  # tp, fp, fn
    flow_mags = []
    for t1, t2, lbl, _ in loader:
        # t1, t2: (1, 4, 3, 512, 512) -> (4, 3, 512, 512)
        x1 = t1[0].cuda(non_blocking=True)
        x2 = t2[0].cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(x1, x2)
            pr = torch.sigmoid(o1["logit_any_512"].float())[:, 0]  # (4, 512, 512)
            if "flow_ba" in o1:
                fl = o1["flow_ba"].float()
                flow_mags.append(float(torch.linalg.vector_norm(fl, dim=1).mean().item()))
            if use_tta:
                pr2 = torch.flip(torch.sigmoid(model(torch.flip(x1, [-1]), torch.flip(x2, [-1]))["logit_any_512"].float())[:, 0], [-1])
                pr = 0.5 * (pr + pr2)
        p_full = torch.zeros((1024, 1024), device=pr.device, dtype=torch.float32)
        p_full[:512, :512] = pr[0]; p_full[:512, 512:] = pr[1]
        p_full[512:, :512] = pr[2]; p_full[512:, 512:] = pr[3]
        gt = (lbl[0].cuda(non_blocking=True) > 0)
        for thr in thrs:
            pm = p_full >= thr
            stats[thr][0] += int((pm & gt).sum().item())
            stats[thr][1] += int((pm & ~gt).sum().item())
            stats[thr][2] += int(((~pm) & gt).sum().item())

    out = {}
    for thr, (tp, fp, fn) in stats.items():
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-8); iou = tp / max(tp + fp + fn, 1)
        out[str(thr)] = {"P": round(p * 100, 2), "R": round(r * 100, 2), "F1": round(f1 * 100, 2), "IoU": round(iou * 100, 2)}
    if flow_mags:
        out["mean_flow_px"] = round(float(np.mean(flow_mags)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["sgac", "dinov3_ctrl"], default="sgac")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--crops_per_epoch", type=int, default=5600)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--unfreeze_last_n", type=int, default=4)
    ap.add_argument("--resume_ckpt", type=Path, default=None)
    ap.add_argument("--lr_scale", type=float, default=1.0)
    ap.add_argument("--use_ema", dest="use_ema", action="store_true", default=True, help="Enable EMA (default: True, decay=0.985).")
    ap.add_argument("--no_ema", dest="use_ema", action="store_false", help="Disable EMA.")
    ap.add_argument("--use_aligner", type=int, default=1)
    ap.add_argument("--out_tag", type=str, default=None)
    ap.add_argument("--data_root", type=Path, default=S2_ROOT)
    ap.add_argument("--out_base", type=Path, default=OUT_BASE)
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    out_dir = args.out_base / (args.out_tag if args.out_tag else f"s2_{args.arch}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_ds = S2LookingTrainDataset(args.data_root, crop_size=512, crops_per_epoch=args.crops_per_epoch)
    va_ds = S2LookingFullDataset(args.data_root, "val")
    te_ds = S2LookingFullDataset(args.data_root, "test")

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = EndToEndS2Model(arch=args.arch, unfreeze_last_n=args.unfreeze_last_n, use_aligner=bool(args.use_aligner)).cuda()
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        model.load_state_dict(torch.load(args.resume_ckpt, map_location="cpu", weights_only=False))
        print(f"[S2 {args.arch}] Loaded resume ckpt {args.resume_ckpt}", flush=True)
    ema = copy.deepcopy(model) if args.use_ema else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)

    vit_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" in n]
    dec_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" not in n]
    opt = torch.optim.AdamW([{"params": vit_p, "lr": 2.5e-5 * args.lr_scale}, {"params": dec_p, "lr": 2.5e-4 * args.lr_scale}], weight_decay=1e-4)
    steps_per_ep = math.ceil(len(tr_loader) / args.accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=1e-6)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[S2Looking {args.arch}] trainable_params={n_train/1e6:.2f}M | epochs={args.epochs} crops/ep={args.crops_per_epoch}", flush=True)

    best_f1 = -1.0; best_ep = 0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        t0 = time.time(); tot_l = 0.0; n_b = len(tr_loader)
        for i, (im1, im2, y, y1, y2, sc) in enumerate(tr_loader):
            im1, im2 = im1.cuda(non_blocking=True), im2.cuda(non_blocking=True)
            y, y1, y2, sc = y.cuda(non_blocking=True), y1.cuda(non_blocking=True), y2.cuda(non_blocking=True), sc.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(im1, im2, detach_flow=(ep < 2))
            if args.arch == "sgac":
                l_cd = (
                    1.0 * _bce_dice(out["logit_any_512"], y, pos_boost=4.0)
                    + 0.22 * _bce_dice(out["logit_early_512"], y1, pos_boost=4.0)
                    + 0.22 * _bce_dice(out["logit_late_512"], y2, pos_boost=4.0)
                    + 0.12 * _bce_dice(out["logit_any"], y, pos_boost=4.0)
                    + 0.08 * F.cross_entropy(out["scene_logit"].float(), sc, label_smoothing=0.05)
                )
                if args.use_aligner:
                    fl = out["flow_ba"].float()
                    unch32 = (F.avg_pool2d(y, 16) < 0.05).float()
                    sem_aw = warp_b_from_a(out["sem_a"].detach().float(), fl)
                    c_sem = (F.normalize(out["sem_b"].detach().float(), dim=1) * F.normalize(sem_aw, dim=1)).sum(1, keepdim=True)
                    l_feat = ((1.0 - c_sem) * unch32).sum() / unch32.sum().clamp_min(1.0)
                    tv = (fl[:, :, 1:, :] - fl[:, :, :-1, :]).abs().mean() + (fl[:, :, :, 1:] - fl[:, :, :, :-1]).abs().mean()
                    loss = l_cd + 0.06 * l_feat + 0.015 * tv + 0.005 * fl.abs().mean()
                else:
                    loss = l_cd
            else:
                loss = _bce_dice(out["logit_any_512"], y, pos_boost=4.0)

            (loss / args.accum).backward()
            tot_l += float(loss.detach())
            if (i + 1) % args.accum == 0 or (i + 1) == n_b:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if ema is not None:
                    with torch.no_grad():
                        for pe, pm in zip(ema.parameters(), model.parameters()):
                            pe.mul_(0.985).add_(pm, alpha=0.015)

        eval_net = ema if ema is not None else model
        if (ep + 1) in (2, 4, 6, 8, 10, 12, 14, 16, 18, args.epochs):
            vm = evaluate_s2(eval_net, va_loader, thrs=(0.45, 0.50, 0.55), use_tta=False)
            f50 = vm["0.5"]["F1"]
            is_best = f50 > best_f1
            if is_best:
                best_f1 = f50; best_ep = ep + 1
                torch.save(eval_net.state_dict(), out_dir / "best.pt")
            print(f"[S2 {args.arch}] Ep {ep+1:02d}/{args.epochs} ({time.time()-t0:4.0f}s) loss={tot_l/n_b:.4f} | VAL@0.5 P={vm['0.5']['P']:.2f}% R={vm['0.5']['R']:.2f}% F1={f50:.2f}% IoU={vm['0.5']['IoU']:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    va_all = evaluate_s2(model, va_loader, thrs=(0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75), use_tta=True)
    thr_keys = [k for k in va_all.keys() if k != "mean_flow_px"]
    best_thr = max(thr_keys, key=lambda k: va_all[k]["F1"])
    te_all = evaluate_s2(model, te_loader, thrs=(0.50, float(best_thr)), use_tta=True)
    rep = {
        "model": f"S2Looking_{args.arch}", "best_epoch": best_ep,
        "best_thr_on_val": float(best_thr),
        "test_flow_mean_px": te_all.get("mean_flow_px", 0.0),
        "val_tta": va_all, "test_tta": te_all,
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    tbest = te_all[str(float(best_thr))]
    print(f"[S2 {args.arch}] FINAL TEST (thr={best_thr}, mean_flow={rep['test_flow_mean_px']:.4f}px) | P={tbest['P']:.2f}% R={tbest['R']:.2f}% F1={tbest['F1']:.2f}% IoU={tbest['IoU']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
