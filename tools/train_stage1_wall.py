"""Stage 1 Trainer & Feature Exporter: Leak-Free Single-Date Native Great Wall Backbone.

Strictly uses ONLY `train` native views from `WallUnalignedCD/samples_dev.jsonl` for optimization
and `val` native views for early stopping / gate verification (`val IoU >= 0.68`, `F1@2m >= 85%`).
Never reads `sealed_test` labels (exports sealed_test features strictly from `requests.json` A/B PNGs!).

Usage:
  # 1. Train leak-free DINOv3 SAT-493M single-date wall backbone (~8-10 min on 1x RTX 4090)
  python train_stage1_wall.py --gpu 0 --epochs 18 --bs 16

  # 2. Export compact memmap view pack for ALL unique views (train + val + sealed_test requests)
  python train_stage1_wall.py --gpu 0 --export_only
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.wall_backbone import DINOv3WallEncoder  # noqa: E402

DATA_ROOT = Path(os.environ.get("SGAC_WALL_DATA", "./data/WallUnalignedCD"))
OUT_ROOT = Path(os.environ.get("SGAC_STAGE1_DIR", "./outputs/stage1_wall"))
DINOV3_DIR = os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m")
HFDEPS_DIR = os.environ.get("SGAC_HFDEPS_DIR", "")


def compute_wall_orientation_128(wall_512: np.ndarray):
    """Compute local wall tangent orientation (cos 2theta, sin 2theta) & valid mask at 128x128 from binary wall mask."""
    fg = (wall_512 == 1).astype(np.float32)
    fg128 = cv2.resize(fg, (128, 128), interpolation=cv2.INTER_AREA)
    wmask = fg128 > 0.20
    if not wmask.any():
        return np.zeros((2, 128, 128), dtype=np.float32), np.zeros((128, 128), dtype=np.float32)
    # Structure tensor on smoothed wall ribbon -> eigenvector with smallest eigenvalue is tangent!
    s = cv2.GaussianBlur(fg128, (5, 5), 1.0)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (7, 7), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (7, 7), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (7, 7), 1.5)
    # Normal angle phi satisfies 2*phi = atan2(2*jxy, jxx - jyy); tangent theta = phi + pi/2 -> 2*theta = 2*phi + pi
    two_phi = np.arctan2(2.0 * jxy, jxx - jyy)
    c2t = -np.cos(two_phi)
    s2t = -np.sin(two_phi)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-5)
    vmask = (wmask & (coh > 0.25)).astype(np.float32)
    return np.stack([c2t, s2t], axis=0).astype(np.float32), vmask


def collect_unique_dev_views(data_root: Path):
    """Deduplicate native views by native_rgb_sha256 separately within `train` and `val`."""
    recs = [json.loads(l) for l in (data_root / "samples_dev.jsonl").read_text("utf8").splitlines() if l.strip()]
    views = {"train": [], "val": []}
    seen = {"train": set(), "val": set()}
    for r in recs:
        sp = r["split"]
        uid = r["id"]
        for side, hkey, wkey in [("A", "native_rgb_sha256_A", "wall_A_nativeA"),
                                 ("B", "native_rgb_sha256_B", "wall_B_nativeB")]:
            h = r[hkey]
            if h in seen[sp]:
                continue
            seen[sp].add(h)
            views[sp].append({
                "key": f"{uid}_{side}",
                "rgb_path": str(data_root / side / f"{uid}.png"),
                "valid_path": str(data_root / f"valid_{side}" / f"{uid}.png"),
                "aux_path": str(data_root / "train_aux" / f"{uid}.npz"),
                "wall_key": wkey,
                "dx": float(r["dx"]),
                "dy": float(r["dy"]),
                "sha": h,
                "is_changed": bool(r["is_changed"]),
            })
    return views


class NativeWallDataset(Dataset):
    def __init__(self, items, augment: bool = False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        rgb = np.asarray(Image.open(it["rgb_path"]), dtype=np.uint8)
        with np.load(it["aux_path"]) as z:
            w512 = z[it["wall_key"]]  # uint8: 0=bg, 1=wall, 255=ignore

        # Compute orientation BEFORE resizing & before dihedral augment
        ori128, omask128 = compute_wall_orientation_128(w512)

        # Downsample wall target to 256x256 cleanly (preserve wall pixels & nodata)
        fg256 = (cv2.resize((w512 == 1).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA) > 0)
        obs256 = (cv2.resize((w512 != 255).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0.75)
        y256 = np.where(fg256, 1.0, 0.0).astype(np.float32)
        m256 = (obs256 | fg256).astype(np.float32)

        if self.augment:
            # 1. Exact 8-way dihedral symmetry (with exact 2theta vector rotation/reflection!)
            k = np.random.randint(0, 4)
            flip = np.random.randint(0, 2)
            if k > 0:
                rgb = np.ascontiguousarray(np.rot90(rgb, k))
                y256 = np.ascontiguousarray(np.rot90(y256, k))
                m256 = np.ascontiguousarray(np.rot90(m256, k))
                ori128 = np.ascontiguousarray(np.rot90(ori128, k, axes=(1, 2)))
                omask128 = np.ascontiguousarray(np.rot90(omask128, k))
                # Rotating CCW by k*90 deg shifts 2*theta by k*pi: flips sign on odd k!
                if k % 2 == 1:
                    ori128 = -ori128
            if flip:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                y256 = np.ascontiguousarray(y256[:, ::-1])
                m256 = np.ascontiguousarray(m256[:, ::-1])
                ori128 = np.ascontiguousarray(ori128[:, :, ::-1])
                omask128 = np.ascontiguousarray(omask128[:, ::-1])
                # Horizontal flip maps theta -> pi - theta => 2theta -> 2pi - 2theta => (cos, -sin)
                ori128[1] = -ori128[1]

            # 2. Radiometric / seasonal color & contrast jitter (forces season-invariance!)
            rf = rgb.astype(np.float32) / 255.0
            gain = np.random.uniform(0.78, 1.25, size=(1, 1, 3)).astype(np.float32)
            bias = np.random.uniform(-0.08, 0.08, size=(1, 1, 3)).astype(np.float32)
            gamma = float(np.random.uniform(0.82, 1.22))
            rf = np.clip(rf, 1e-4, 1.0) ** gamma
            rf = np.clip(rf * gain + bias, 0.0, 1.0)
            if np.random.rand() < 0.25:
                # Mild synthetic haze/blur augmentation
                haze = np.random.uniform(0.05, 0.22)
                rf = rf * (1.0 - haze) + haze * np.random.uniform(0.45, 0.70)
            if np.random.rand() < 0.20:
                rf = cv2.GaussianBlur(rf, (3, 3), np.random.uniform(0.3, 0.8))
        else:
            rf = rgb.astype(np.float32) / 255.0

        return (
            torch.from_numpy(rf.transpose(2, 0, 1).copy()),
            torch.from_numpy(y256[None].copy()),
            torch.from_numpy(m256[None].copy()),
            torch.from_numpy(ori128.copy()),
            torch.from_numpy(omask128[None].copy()),
            float(it["dx"]),
            float(it["dy"]),
        )


def wall_loss_fn(wall_logit, y256, m256, orient_xy, ori128, omask128):
    # Masked BCE (positive upweight 3.0 since walls are ~3-5% of pixels) + Batch-Pooled Soft Dice
    pos_w = torch.tensor([3.0], device=wall_logit.device, dtype=wall_logit.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(wall_logit, y256, pos_weight=pos_w, reduction="none")
    bce = (bce_raw * m256).sum() / m256.sum().clamp_min(1.0)

    p = torch.sigmoid(wall_logit) * m256
    t = y256 * m256
    inter = (p * t).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (p.sum() + t.sum() + 1.0)

    # Cosine orientation loss on wall pixels
    cos_sim = (orient_xy * ori128).sum(dim=1, keepdim=True)
    ori_loss = ((1.0 - cos_sim) * omask128).sum() / omask128.sum().clamp_min(1.0)

    return bce + 1.0 * dice + 0.20 * ori_loss, float(bce.item()), float(dice.item()), float(ori_loss.item())


@torch.no_grad()
def evaluate_val(model, loader, device):
    model.eval()
    tp = fp = fn = 0.0
    cl_tp_p = cl_tot_p = cl_tp_g = cl_tot_g = 0
    for rgb, y256, m256, _, _, dxs, dys in loader:
        rgb = rgb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(rgb)
        probs = torch.sigmoid(out["wall_logit"]).float().cpu().numpy()[:, 0]
        ys = y256.numpy()[:, 0]
        ms = m256.numpy()[:, 0] > 0.5
        for b in range(len(probs)):
            valid = ms[b]
            pred = (probs[b] >= 0.5) & valid
            gt = (ys[b] >= 0.5) & valid
            tp += float((pred & gt).sum())
            fp += float((pred & ~gt).sum())
            fn += float((~pred & gt).sum())
            # Centerline F1@2m on 256x256 (spacing = 2*dx, 2*dy)
            if gt.any() or pred.any():
                sk_p = skeletonize(pred) if pred.any() else np.zeros_like(pred)
                sk_g = skeletonize(gt) if gt.any() else np.zeros_like(gt)
                sx, sy = float(dxs[b]) * 2.0, float(dys[b]) * 2.0
                if sk_p.any():
                    cl_tot_p += int(sk_p.sum())
                    if sk_g.any():
                        dt_g = distance_transform_edt(~sk_g, sampling=(sy, sx))
                        cl_tp_p += int((dt_g[sk_p] <= 2.0).sum())
                if sk_g.any():
                    cl_tot_g += int(sk_g.sum())
                    if sk_p.any():
                        dt_p = distance_transform_edt(~sk_p, sampling=(sy, sx))
                        cl_tp_g += int((dt_p[sk_g] <= 2.0).sum())

    iou = tp / max(tp + fp + fn, 1.0)
    p2 = cl_tp_p / max(cl_tot_p, 1)
    r2 = cl_tp_g / max(cl_tot_g, 1)
    f2 = 2 * p2 * r2 / max(p2 + r2, 1e-8)
    return {"iou": round(iou, 4), "p2m": round(p2, 4), "r2m": round(r2, 4), "f1_2m": round(f2, 4)}


@torch.no_grad()
def export_all_views(model, data_root: Path, out_dir: Path, device, bs: int = 32):
    """Export compact memmap view pack for EVERY unique native view across train + val + sealed_test!
    Strictly reads ONLY A/ and B/ PNGs (never touches sealed_test labels!).
    """
    pack_dir = out_dir / "view_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    # Collect all pair IDs from dev + sealed_test/requests.json
    dev_recs = [json.loads(l) for l in (data_root / "samples_dev.jsonl").read_text("utf8").splitlines() if l.strip()]
    test_reqs = json.loads((data_root / "sealed_test/requests.json").read_text("utf8"))
    all_ids = [r["id"] for r in dev_recs] + [r["id"] for r in test_reqs]

    # Deduplicate by (path -> content sha256) so shared single-date tiles within the same split aren't stored twice
    view_list = []
    pair_to_idx = {}
    sha_to_idx = {}
    import hashlib
    for uid in all_ids:
        for side in ("A", "B"):
            p = data_root / side / f"{uid}.png"
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h not in sha_to_idx:
                sha_to_idx[h] = len(view_list)
                view_list.append({"idx": len(view_list), "path": str(p), "sha": h})
            pair_to_idx[f"{uid}_{side}"] = sha_to_idx[h]

    N = len(view_list)
    print(f"Exporting {N} unique native views (covering {len(all_ids)} pairs = {2*len(all_ids)} views) -> {pack_dir}", flush=True)
    mm_sem = np.memmap(pack_dir / "sem.fp16", dtype=np.float16, mode="w+", shape=(N, 128, 32, 32))
    mm_f = np.memmap(pack_dir / "f.fp16", dtype=np.float16, mode="w+", shape=(N, 64, 128, 128))
    mm_wall = np.memmap(pack_dir / "wall.fp16", dtype=np.float16, mode="w+", shape=(N, 256, 256))
    mm_ori = np.memmap(pack_dir / "orient.fp16", dtype=np.float16, mode="w+", shape=(N, 2, 128, 128))
    mm_rgb = np.memmap(pack_dir / "rgb256.u8", dtype=np.uint8, mode="w+", shape=(N, 3, 256, 256))

    model.eval()
    t0 = time.time()
    for i0 in range(0, N, bs):
        batch = view_list[i0:i0 + bs]
        imgs = [np.asarray(Image.open(b["path"]), dtype=np.uint8) for b in batch]
        for k, im in enumerate(imgs):
            r256 = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
            mm_rgb[i0 + k] = r256.transpose(2, 0, 1)
        x = torch.from_numpy(np.stack([im.transpose(2, 0, 1) for im in imgs], axis=0)).float().div_(255.0).to(device)
        # 2-way flip TTA for super-clean exported features & wall probabilities
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(x)
            o2 = model(torch.flip(x, dims=[-1]))
        sem = 0.5 * (o1["sem"].float() + torch.flip(o2["sem"].float(), dims=[-1]))
        f = 0.5 * (o1["f"].float() + torch.flip(o2["f"].float(), dims=[-1]))
        wp = 0.5 * (torch.sigmoid(o1["wall_logit"].float()) + torch.flip(torch.sigmoid(o2["wall_logit"].float()), dims=[-1]))
        o2_ori = torch.flip(o2["orient_xy"].float(), dims=[-1])
        o2_ori[:, 1] = -o2_ori[:, 1]
        ori = F.normalize(0.5 * (o1["orient_xy"].float() + o2_ori), dim=1, eps=1e-5)

        i1 = i0 + len(batch)
        mm_sem[i0:i1] = sem.cpu().numpy().astype(np.float16)
        mm_f[i0:i1] = f.cpu().numpy().astype(np.float16)
        mm_wall[i0:i1] = wp[:, 0].cpu().numpy().astype(np.float16)
        mm_ori[i0:i1] = ori.cpu().numpy().astype(np.float16)
        if (i1 % 640 == 0) or i1 == N:
            print(f"  exported {i1}/{N} views ({time.time()-t0:.1f}s)", flush=True)

    for mm in (mm_sem, mm_f, mm_wall, mm_ori, mm_rgb):
        mm.flush()
    meta = {
        "N": N,
        "shapes": {
            "sem": [N, 128, 32, 32], "f": [N, 64, 128, 128],
            "wall": [N, 256, 256], "orient": [N, 2, 128, 128], "rgb256": [N, 3, 256, 256],
        },
        "pair_to_idx": pair_to_idx,
    }
    (pack_dir / "meta.json").write_text(json.dumps(meta), "utf8")
    print(f"Saved memmap view_pack ({N} views) to {pack_dir} in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--lr_vit", type=float, default=3e-5)
    ap.add_argument("--unfreeze_last_n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export_only", action="store_true")
    ap.add_argument("--skip_export", action="store_true")
    args = ap.parse_args()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(f"cuda:{args.gpu}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_ROOT / "best_wall_backbone.pt"

    model = DINOv3WallEncoder(DINOV3_DIR, HFDEPS_DIR, unfreeze_last_n=args.unfreeze_last_n).to(device)
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot_p = sum(p.numel() for p in model.parameters())
    print(f"DINOv3WallEncoder ready on cuda:{args.gpu} | trainable={n_train_p/1e6:.2f}M / total={n_tot_p/1e6:.2f}M", flush=True)

    if not args.export_only:
        views = collect_unique_dev_views(DATA_ROOT)
        # Filter out views whose native wall label is largely unobserved (< 70% valid pixels)
        def _keep_labeled(vlist):
            kept = []
            for it in vlist:
                with np.load(it["aux_path"]) as z:
                    obs = float((z[it["wall_key"]] != 255).mean())
                if obs >= 0.70:
                    kept.append(it)
            return kept
        tr_views = _keep_labeled(views["train"])
        va_views = _keep_labeled(views["val"])
        print(f"Unique labeled native views -> train={len(tr_views)} (from {len(views['train'])}), val={len(va_views)} (from {len(views['val'])})", flush=True)

        tr_loader = DataLoader(NativeWallDataset(tr_views, augment=True), batch_size=args.bs, shuffle=True,
                               num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
        va_loader = DataLoader(NativeWallDataset(va_views, augment=False), batch_size=args.bs * 2, shuffle=False,
                               num_workers=4, pin_memory=True, persistent_workers=True)

        vit_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        opt = torch.optim.AdamW([
            {"params": vit_params, "lr": args.lr_vit, "weight_decay": 0.02},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ])
        total_steps = args.epochs * len(tr_loader)
        warmup = len(tr_loader)
        def lr_fn(step):
            if step < warmup:
                return float(step + 1) / float(max(1, warmup))
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        best_score = -1.0
        history = []
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            ls_tot = ls_bce = ls_dice = ls_ori = 0.0
            n_st = 0
            for rgb, y256, m256, ori128, omask128, _, _ in tr_loader:
                rgb = rgb.to(device, non_blocking=True)
                y256 = y256.to(device, non_blocking=True)
                m256 = m256.to(device, non_blocking=True)
                ori128 = ori128.to(device, non_blocking=True)
                omask128 = omask128.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(rgb)
                    loss, lb, ld, lo = wall_loss_fn(out["wall_logit"], y256, m256, out["orient_xy"], ori128, omask128)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                ls_tot += float(loss.item()); ls_bce += lb; ls_dice += ld; ls_ori += lo; n_st += 1

            metrics = evaluate_val(model, va_loader, device)
            score = 0.5 * metrics["iou"] + 0.5 * metrics["f1_2m"]
            rec = {"epoch": ep, "loss": round(ls_tot / n_st, 4), "bce": round(ls_bce / n_st, 4),
                   "dice": round(ls_dice / n_st, 4), "ori": round(ls_ori / n_st, 4), **metrics, "sec": round(time.time() - t0, 1)}
            history.append(rec)
            tag = ""
            if score > best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "metrics": metrics, "epoch": ep}, ckpt_path)
                tag = "  <-- BEST"
            print(f"Ep {ep:02d}/{args.epochs} ({rec['sec']:4.1f}s) | loss={rec['loss']:.4f} (bce={rec['bce']:.3f} dice={rec['dice']:.3f} ori={rec['ori']:.3f}) | "
                  f"VAL IoU={metrics['iou']:.4f} P2m={metrics['p2m']:.4f} R2m={metrics['r2m']:.4f} F1@2m={metrics['f1_2m']:.4f}{tag}", flush=True)
        (OUT_ROOT / "train_history.json").write_text(json.dumps(history, indent=2), "utf8")

    if not args.skip_export:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded best checkpoint (ep={ckpt['epoch']}, metrics={ckpt['metrics']}) for full view_pack export...", flush=True)
        export_all_views(model, DATA_ROOT, OUT_ROOT, device, bs=32)


if __name__ == "__main__":
    main()
