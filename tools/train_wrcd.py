"""Unified SGAC-Net Pipeline on WRCD & WRCD-Unaligned (ISPRS'25 ChangeRD +-25px Perspective Protocol).

Two clean stages (100% identical architecture to WallUnalignedCD; zero dataset-specific hacks):
  1. `--stage enc`: Train shared leak-free `DINOv3WallEncoder` (official DINOv3 ViT-L/16 SAT-493M)
     strictly on `WRCD train_fit (756)` single-date road views (`label_A_raw`, `label_B`),
     and pack `(sem 32x32, f 128x128, struct 256x256, ori 128x128, rgb256)` for ALL views
     (`A_raw`, `A_offset`, `B`) of `train + test`.
  2. `--stage sgac --unaligned {0, 1}`: Train single-model `SGACNet(out_res=512, use_aligner=True)`
     on `WRCD` (unaligned=0) or `WRCD-Unaligned` (unaligned=1) with direction-asymmetric road
     change supervision (removed vs newly-built road) + hard unchanged-road mining. When
     `--unaligned 1`, also runs zero-shot transfer evaluation on native WRCD test pairs.
  3. `--stage all` (default): Runs `--stage enc` followed by `--stage sgac`.

Evaluates EVERY method on official WRCD `test (980)` under BOTH:
  - Standard pixel road-CD metrics: P, R, F1, IoU
  - Centerline geometric metrics (`dx = dy = 1.14 m/px` Google Earth L17): P@5m, R@5m, F1@5m, F1@2m
"""
import os
import argparse
import copy
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.wall_backbone import DINOv3WallEncoder  # noqa: E402
from sgac_net.models.sgac_net import SGACNet, ConvGN, ResGN, warp_b_from_a, corr_volume_bilinear_ce  # noqa: E402
from train_wall import apply_online_synthetic_shift_to_a  # noqa: E402
from sgac_net.models.tas_decode import decode_one_tile  # noqa: E402


WRCD_DIR = Path(os.environ.get("SGAC_WRCD_UNALIGNED", "./data/WRCD_Unaligned"))
OUT_BASE = Path(os.environ.get("SGAC_OUT_WRCD", "./outputs/wrcd"))
DINOV3_DIR = os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m")
HFDEPS_DIR = os.environ.get("SGAC_HFDEPS_DIR", "")
WRCD_GSD = 1.14  # meters/pixel (Google Earth L17 Wuhan)


def _load_list(p: Path):
    return [x.strip() for x in p.read_text("utf-8").splitlines() if x.strip()]


def compute_orient_128(mask512: np.ndarray):
    fg = (mask512 > 127).astype(np.float32)
    fg128 = cv2.resize(fg, (128, 128), interpolation=cv2.INTER_AREA)
    wmask = fg128 > 0.20
    if not wmask.any():
        return np.zeros((2, 128, 128), dtype=np.float32), np.zeros((128, 128), dtype=np.float32)
    s = cv2.GaussianBlur(fg128, (5, 5), 1.0)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (7, 7), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (7, 7), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (7, 7), 1.5)
    two_phi = np.arctan2(2.0 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-5)
    vm = (wmask & (coh > 0.20)).astype(np.float32)
    return np.stack([-np.cos(two_phi), -np.sin(two_phi)], axis=0).astype(np.float32), vm


def eval_wrcd_metrics(pred_probs_512: dict, names: list, data_dir: Path, thr: float = 0.5, gsd: float = WRCD_GSD, workers: int = 8):
    """Compute BOTH exact pixel (P/R/F1/IoU) AND centerline (P@5m/R@5m/F1@5m/F1@2m) metrics on WRCD."""
    def _one(fn):
        gt = np.asarray(Image.open(data_dir / "label" / fn).convert("L")) > 127
        pr = pred_probs_512[fn] >= thr
        tp = int(np.sum(pr & gt))
        fp = int(np.sum(pr & ~gt))
        fn_ = int(np.sum((~pr) & gt))

        gt_sk = skeletonize(gt) if gt.any() else np.zeros_like(gt)
        pr_sk = skeletonize(pr) if pr.any() else np.zeros_like(pr)
        p_m = float(pr_sk.sum()) * gsd
        g_m = float(gt_sk.sum()) * gsd
        p5 = r5 = p2 = r2 = 0.0
        if pr_sk.any() and gt_sk.any():
            dg = distance_transform_edt(~gt_sk, sampling=(gsd, gsd))
            dp = distance_transform_edt(~pr_sk, sampling=(gsd, gsd))
            p5 = float((dg[pr_sk] <= 5.0).sum()) * gsd
            p2 = float((dg[pr_sk] <= 2.0).sum()) * gsd
            r5 = float((dp[gt_sk] <= 5.0).sum()) * gsd
            r2 = float((dp[gt_sk] <= 2.0).sum()) * gsd
        neg_alarm = 1 if ((not gt.any()) and pr.any()) else 0
        is_neg = 1 if (not gt.any()) else 0
        return tp, fp, fn_, p5, p_m, r5, g_m, p2, r2, neg_alarm, is_neg

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, names))
    s = np.sum(rows, axis=0)
    tp, fp, fn_, p5, pm, r5, gm, p2, r2, n_alm, n_neg = s
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn_, 1)
    f1 = 2 * p * r / max(p + r, 1e-8); iou = tp / max(tp + fp + fn_, 1)
    cp5 = p5 / max(pm, 1e-8); cr5 = r5 / max(gm, 1e-8); cf5 = 2 * cp5 * cr5 / max(cp5 + cr5, 1e-8)
    cp2 = p2 / max(pm, 1e-8); cr2 = r2 / max(gm, 1e-8); cf2 = 2 * cp2 * cr2 / max(cp2 + cr2, 1e-8)
    return {
        "pixel": {"P": round(p * 100, 2), "R": round(r * 100, 2), "F1": round(f1 * 100, 2), "IoU": round(iou * 100, 2)},
        "centerline_5m": {"P": round(cp5 * 100, 2), "R": round(cr5 * 100, 2), "F1": round(cf5 * 100, 2)},
        "centerline_2m": {"P": round(cp2 * 100, 2), "R": round(cr2 * 100, 2), "F1": round(cf2 * 100, 2)},
        "neg_alarms": {"count": int(n_alm), "n_neg": int(n_neg), "rate_pct": round(n_alm / max(n_neg, 1) * 100, 2)},
    }


# ---------------- STAGE 1: Single-Date DINOv3 Road Structure Encoder ----------------
class WRCDRoadViewDataset(Dataset):
    def __init__(self, root: Path, items: list, augment: bool = False):
        self.root = root
        self.items = items  # list of (img_rel, mask_rel)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_rel, mask_rel = self.items[idx]
        rgb = np.asarray(Image.open(self.root / img_rel).convert("RGB"), dtype=np.uint8)
        msk = np.asarray(Image.open(self.root / mask_rel).convert("L"), dtype=np.uint8)
        if self.augment:
            k = random.randint(0, 3)
            if k:
                rgb = np.rot90(rgb, k); msk = np.rot90(msk, k)
            if random.random() < 0.5:
                rgb = rgb[:, ::-1]; msk = msk[:, ::-1]
            rgb = np.ascontiguousarray(rgb); msk = np.ascontiguousarray(msk)
        ori, vm = compute_orient_128(msk)
        m256 = (cv2.resize((msk > 127).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0.25).astype(np.float32)
        return (
            torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(m256[None]),
            torch.from_numpy(ori),
            torch.from_numpy(vm[None]),
        )


def run_stage_enc(args):
    out_dir = args.out_base / "stage1_road"
    pack_dir = out_dir / "view_pack"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_names = _load_list(args.data_dir / "list" / "train_fit.txt")
    va_names = _load_list(args.data_dir / "list" / "train_val.txt")
    all_tr = _load_list(args.data_dir / "list" / "train.txt")
    all_te = _load_list(args.data_dir / "list" / "test.txt")

    ckpt_path = out_dir / "road_enc_best.pt"
    model = DINOv3WallEncoder(DINOV3_DIR, HFDEPS_DIR, unfreeze_last_n=6).cuda()

    if not ckpt_path.exists():
        # Include both A_raw, A_offset, and B single-date views strictly from train_fit!
        tr_items = (
            [(f"A_raw/{fn}", f"label_A_raw/{fn}") for fn in tr_names]
            + [(f"A_offset/{fn}", f"label_A_offset/{fn}") for fn in tr_names]
            + [(f"B/{fn}", f"label_B/{fn}") for fn in tr_names]
        )
        va_items = [(f"A_raw/{fn}", f"label_A_raw/{fn}") for fn in va_names] + [(f"B/{fn}", f"label_B/{fn}") for fn in va_names]
        tr_loader = DataLoader(WRCDRoadViewDataset(args.data_dir, tr_items, True), batch_size=8, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        va_loader = DataLoader(WRCDRoadViewDataset(args.data_dir, va_items, False), batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

        vit_p = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
        head_p = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
        opt = torch.optim.AdamW([{"params": vit_p, "lr": 3e-5}, {"params": head_p, "lr": 3e-4}], weight_decay=1e-4)
        accum = 2
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.enc_epochs * math.ceil(len(tr_loader) / accum), eta_min=1e-6)

        best_iou = -1.0
        for ep in range(args.enc_epochs):
            model.train(); opt.zero_grad(set_to_none=True); t0 = time.time(); n_b = len(tr_loader)
            for i, (rgb, m256, ori, vm) in enumerate(tr_loader):
                rgb, m256, ori, vm = rgb.cuda(), m256.cuda(), ori.cuda(), vm.cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(rgb)
                lg = o["wall_logit"].float()
                w = 1.0 + 4.0 * m256
                bce = (F.binary_cross_entropy_with_logits(lg, m256, reduction="none") * w).sum() / w.sum()
                pr = torch.sigmoid(lg)
                dice = 1.0 - (2.0 * (pr * m256).sum() + 1.0) / (pr.sum() + m256.sum() + 1.0)
                ori_l = ((1.0 - (o["orient_xy"].float() * ori).sum(dim=1, keepdim=True)) * vm).sum() / vm.sum().clamp_min(1.0)
                loss = (bce + dice + 0.25 * ori_l) / accum
                loss.backward()
                if (i + 1) % accum == 0 or (i + 1) == n_b:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

            model.eval(); tp = fp = fn = 0
            with torch.inference_mode():
                for rgb, m256, _, _ in va_loader:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pr = torch.sigmoid(model(rgb.cuda())["wall_logit"].float()).cpu() >= 0.5
                    g = m256 >= 0.5
                    tp += int((pr & g).sum()); fp += int((pr & ~g).sum()); fn += int(((~pr) & g).sum())
            iou = tp / max(tp + fp + fn, 1); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            is_best = iou > best_iou
            if is_best:
                best_iou = iou
                torch.save(model.state_dict(), ckpt_path)
            print(f"[WRCD-Enc] Ep {ep+1:02d}/{args.enc_epochs} ({time.time()-t0:4.1f}s) | val road F1={f1*100:.2f}% IoU={iou*100:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    # Export memmap view_pack for ALL (A_raw, A_offset, B) views across train + test!
    if (pack_dir / "meta.json").exists():
        print(f"[WRCD-Enc] view_pack already exists at {pack_dir}", flush=True)
        return
    pack_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    model.eval()

    all_names = all_tr + all_te
    views = []
    for fn in all_names:
        views.append((f"{fn}__A_raw", f"A_raw/{fn}"))
        views.append((f"{fn}__A_offset", f"A_offset/{fn}"))
        views.append((f"{fn}__B", f"B/{fn}"))
    N = len(views)
    p2i = {k: i for i, (k, _) in enumerate(views)}

    mm_sem = np.memmap(pack_dir / "sem.fp16", dtype=np.float16, mode="w+", shape=(N, 128, 32, 32))
    mm_f = np.memmap(pack_dir / "f.fp16", dtype=np.float16, mode="w+", shape=(N, 64, 128, 128))
    mm_st = np.memmap(pack_dir / "struct.fp16", dtype=np.float16, mode="w+", shape=(N, 256, 256))
    mm_ori = np.memmap(pack_dir / "orient.fp16", dtype=np.float16, mode="w+", shape=(N, 2, 128, 128))
    mm_rgb = np.memmap(pack_dir / "rgb256.u8", dtype=np.uint8, mode="w+", shape=(N, 3, 256, 256))

    t0 = time.time()
    bs = 16
    with torch.inference_mode():
        for i0 in range(0, N, bs):
            chunk = views[i0:i0 + bs]
            imgs = [np.asarray(Image.open(args.data_dir / rel).convert("RGB"), dtype=np.uint8) for _, rel in chunk]
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().cuda() / 255.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model(x)
            mm_sem[i0:i0 + len(chunk)] = o["sem"].float().cpu().numpy().astype(np.float16)
            mm_f[i0:i0 + len(chunk)] = o["f"].float().cpu().numpy().astype(np.float16)
            mm_st[i0:i0 + len(chunk)] = torch.sigmoid(o["wall_logit"].float())[:, 0].cpu().numpy().astype(np.float16)
            mm_ori[i0:i0 + len(chunk)] = o["orient_xy"].float().cpu().numpy().astype(np.float16)
            for j, im in enumerate(imgs):
                mm_rgb[i0 + j] = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)

    for mm in (mm_sem, mm_f, mm_st, mm_ori, mm_rgb):
        mm.flush()
    meta = {
        "pair_to_idx": p2i,
        "shapes": {
            "sem": [N, 128, 32, 32], "f": [N, 64, 128, 128],
            "struct": [N, 256, 256], "orient": [N, 2, 128, 128], "rgb256": [N, 3, 256, 256],
        },
    }
    (pack_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[WRCD-Enc] Exported {N} views to {pack_dir} in {time.time()-t0:.1f}s", flush=True)


# ---------------- STAGE 2: Unified SGAC-Net on WRCD & WRCD-Unaligned ----------------
def _dihedral_map(arr, k, flip):
    a = np.rot90(arr, k, axes=(-2, -1)) if k else arr
    if flip:
        a = a[..., ::-1]
    return np.ascontiguousarray(a)


def _dihedral_flow(fl, k, flip):
    fx, fy = fl[0], fl[1]
    for _ in range(k):
        fx, fy = np.rot90(fy, 1), np.rot90(-fx, 1)
    if flip:
        fx = -fx[:, ::-1]; fy = fy[:, ::-1]
    return np.ascontiguousarray(np.stack([fx, fy], axis=0))


def _dihedral_ori(o, k, flip):
    if k:
        o = np.rot90(o, k, axes=(1, 2))
        if k % 2 == 1:
            o = -o
    if flip:
        o = o[:, :, ::-1].copy(); o[1] = -o[1]
    return np.ascontiguousarray(o)


class WRCDPairDataset(Dataset):
    def __init__(self, names: list, data_dir: Path, pack_dir: Path, unaligned: bool, augment: bool = False):
        self.names = names
        self.data_dir = data_dir
        self.unaligned = unaligned
        self.augment = augment
        meta = json.loads((pack_dir / "meta.json").read_text("utf-8"))
        self.p2i = meta["pair_to_idx"]
        self.mm_sem = np.memmap(pack_dir / "sem.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["sem"]))
        self.mm_f = np.memmap(pack_dir / "f.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["f"]))
        self.mm_st = np.memmap(pack_dir / "struct.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["struct"]))
        self.mm_ori = np.memmap(pack_dir / "orient.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["orient"]))
        self.mm_rgb = np.memmap(pack_dir / "rgb256.u8", dtype=np.uint8, mode="r", shape=tuple(meta["shapes"]["rgb256"]))

        self.pos_flags = [(np.asarray(Image.open(data_dir / "label" / fn).convert("L")) > 127).any() for fn in names]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        fn = self.names[idx]
        ak = f"{fn}__A_offset" if self.unaligned else f"{fn}__A_raw"
        bk = f"{fn}__B"
        ia, ib = self.p2i[ak], self.p2i[bk]

        sem_a = np.array(self.mm_sem[ia], dtype=np.float32)
        sem_b = np.array(self.mm_sem[ib], dtype=np.float32)
        f_a = np.array(self.mm_f[ia], dtype=np.float32)
        f_b = np.array(self.mm_f[ib], dtype=np.float32)
        sa = np.array(self.mm_st[ia], dtype=np.float32)[None]
        sb = np.array(self.mm_st[ib], dtype=np.float32)[None]
        oa = np.array(self.mm_ori[ia], dtype=np.float32)
        ob = np.array(self.mm_ori[ib], dtype=np.float32)
        ra = np.array(self.mm_rgb[ia], dtype=np.float32) / 255.0
        rb = np.array(self.mm_rgb[ib], dtype=np.float32) / 255.0

        lbl = (np.asarray(Image.open(self.data_dir / "label" / fn).convert("L")) > 127).astype(np.float32)
        la = (np.asarray(Image.open(self.data_dir / "label_A_raw" / fn).convert("L")) > 127).astype(np.float32)
        lb = (np.asarray(Image.open(self.data_dir / "label_B" / fn).convert("L")) > 127).astype(np.float32)

        # Exact directional road change & hard unchanged-road masks
        y_early = ((lbl > 0.5) & (la > 0.5) & (lb < 0.5)).astype(np.float32)
        y_late = ((lbl > 0.5) & (lb > 0.5) & (la < 0.5)).astype(np.float32)
        # Fallback: if a changed pixel appears in neither la nor lb, include in both
        rem = ((lbl > 0.5) & (y_early < 0.5) & (y_late < 0.5)).astype(np.float32)
        y_late = np.maximum(y_late, rem)
        uw = (((la > 0.5) | (lb > 0.5)) & (lbl < 0.5)).astype(np.float32)

        if self.unaligned:
            with np.load(self.data_dir / "flow_ba_gt" / f"{Path(fn).stem}.npz") as z:
                fl_gt = z["flow_ba"].astype(np.float32)
                vg = z["valid_ba"].astype(np.float32)
        else:
            fl_gt = np.zeros((2, 64, 64), dtype=np.float32)
            vg = np.ones((64, 64), dtype=np.float32)

        if self.augment:
            k, f = random.randint(0, 3), random.randint(0, 1)
            if k or f:
                sem_a = _dihedral_map(sem_a, k, f); sem_b = _dihedral_map(sem_b, k, f)
                f_a = _dihedral_map(f_a, k, f); f_b = _dihedral_map(f_b, k, f)
                sa = _dihedral_map(sa, k, f); sb = _dihedral_map(sb, k, f)
                oa = _dihedral_ori(oa, k, f); ob = _dihedral_ori(ob, k, f)
                ra = _dihedral_map(ra, k, f); rb = _dihedral_map(rb, k, f)
                fl_gt = _dihedral_flow(fl_gt, k, f); vg = _dihedral_map(vg, k, f)
                lbl = _dihedral_map(lbl, k, f); y_early = _dihedral_map(y_early, k, f)
                y_late = _dihedral_map(y_late, k, f); uw = _dihedral_map(uw, k, f)

        has_e = y_early.sum() > 20; has_l = y_late.sum() > 20
        sc = 3 if (has_e and has_l) else (1 if has_e else (2 if has_l else (2 if lbl.sum() > 20 else 0)))
        return {
            "fn": fn,
            "sem_a": torch.from_numpy(sem_a), "sem_b": torch.from_numpy(sem_b),
            "f_a": torch.from_numpy(f_a), "f_b": torch.from_numpy(f_b),
            "sa": torch.from_numpy(sa), "sb": torch.from_numpy(sb),
            "oa": torch.from_numpy(oa), "ob": torch.from_numpy(ob),
            "ra": torch.from_numpy(ra), "rb": torch.from_numpy(rb),
            "flow_gt": torch.from_numpy(fl_gt), "val_gt": torch.from_numpy(vg[None]),
            "y_any": torch.from_numpy(lbl[None]),
            "y_early": torch.from_numpy(y_early[None]),
            "y_late": torch.from_numpy(y_late[None]),
            "uw": torch.from_numpy(uw[None]),
            "scene": torch.tensor(sc, dtype=torch.long),
        }


def _bce_dice(logit, target, hard_neg=None, pos_boost=5.0):
    t = target.float()
    if logit.shape[-2:] != t.shape[-2:]:
        t = F.interpolate(t, size=logit.shape[-2:], mode="area")
        if hard_neg is not None:
            hard_neg = F.interpolate(hard_neg.float(), size=logit.shape[-2:], mode="area")
    w = 1.0 + pos_boost * (t > 0.1).float()
    if hard_neg is not None:
        w = w * (1.0 + 2.0 * (hard_neg > 0.2).float() * (t <= 0.1).float())
    l_bce = (F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
    pr = torch.sigmoid(logit.float())
    l_dice = 1.0 - (2.0 * (pr * t).sum() + 1.0) / (pr.sum() + t.sum() + 1.0)
    return l_bce + l_dice


def run_stage_sgac(args):
    pack_dir = args.out_base / "stage1_road" / "view_pack"
    tag = ("sgac_wrcd_unaligned" if args.unaligned else "sgac_wrcd_aligned") + args.tag_suffix
    out_dir = args.out_base / tag
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_names = _load_list(args.data_dir / "list" / "train_fit.txt")
    va_names = _load_list(args.data_dir / "list" / "train_val.txt")
    te_names = _load_list(args.data_dir / "list" / "test.txt")

    tr_ds = WRCDPairDataset(tr_names, args.data_dir, pack_dir, bool(args.unaligned), augment=True)
    va_ds = WRCDPairDataset(va_names, args.data_dir, pack_dir, bool(args.unaligned), augment=False)
    te_ds = WRCDPairDataset(te_names, args.data_dir, pack_dir, bool(args.unaligned), augment=False)

    weights = [2.0 if p else 1.0 for p in tr_ds.pos_flags]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_ds), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=8, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    model = SGACNet(sem_dim=128, f_dim=64, out_res=512, use_aligner=bool(args.unaligned), max_persp_px=48.0, max_fine_px=20.0).cuda()
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_loader), eta_min=1e-6)
    print(f"[{tag}] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | train={len(tr_ds)} val={len(va_ds)} test={len(te_ds)}", flush=True)

    @torch.inference_mode()
    def _predict(net, loader, use_tta=False):
        net.eval()
        out_p = {}
        al_errs = []
        for b in loader:
            dev = next(net.parameters()).device
            sa, sb = b["sem_a"].to(dev), b["sem_b"].to(dev)
            fa, fb = b["f_a"].to(dev), b["f_b"].to(dev)
            sta, stb = b["sa"].to(dev), b["sb"].to(dev)
            oa, ob = b["oa"].to(dev), b["ob"].to(dev)
            ra, rb = b["ra"].to(dev), b["rb"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = net(sa, sb, fa, fb, sta, stb, oa, ob, ra, rb)
            pr = torch.sigmoid(o["logit_any_512"].float())[:, 0]
            if use_tta:
                def _hf(x): return torch.flip(x, [-1])
                def _hfo(x):
                    y = torch.flip(x, [-1]).clone(); y[:, 1] = -y[:, 1]; return y
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o2 = net(_hf(sa), _hf(sb), _hf(fa), _hf(fb), _hf(sta), _hf(stb), _hfo(oa), _hfo(ob), _hf(ra), _hf(rb))
                pr = 0.5 * (pr + torch.flip(torch.sigmoid(o2["logit_any_512"].float()), [-1])[:, 0])
            pr_np = pr.cpu().numpy()
            if args.unaligned:
                fl_p = o["flow_ba"].float().cpu().numpy()
                fl_g = b["flow_gt"].numpy()
                vg = b["val_gt"].numpy()[:, 0] > 0.5
                for j in range(len(b["fn"])):
                    if vg[j].any():
                        al_errs.append(float(np.median(np.hypot(fl_p[j, 0] - fl_g[j, 0], fl_p[j, 1] - fl_g[j, 1])[vg[j]])))
            for j, fn in enumerate(b["fn"]):
                out_p[fn] = pr_np[j]
        al_med = round(float(np.median(al_errs)), 2) if al_errs else 0.0
        return out_p, al_med

    best_f1 = -1.0; best_ep = 0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); n_b = 0
        for b in tr_loader:
            for k in ("sem_a", "sem_b", "f_a", "f_b", "sa", "sb", "oa", "ob", "ra", "rb", "flow_gt", "val_gt", "y_any", "y_early", "y_late", "uw", "scene"):
                b[k] = b[k].cuda(non_blocking=True)
            if args.unaligned:
                b["wa"] = b["sa"]
                b = apply_online_synthetic_shift_to_a(b, max_shift_px=12.0, max_persp_px=8.0, prob=0.50)
                b["sa"] = b["wa"]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model(b["sem_a"], b["sem_b"], b["f_a"], b["f_b"], b["sa"], b["sb"], b["oa"], b["ob"], b["ra"], b["rb"], detach_flow=(ep < 4))
            l_cd = (
                1.2 * _bce_dice(o["logit_any_512"], b["y_any"], b["uw"], 9.0)
                + 0.45 * _bce_dice(o["logit_early_512"], b["y_early"], b["uw"], 8.0)
                + 0.45 * _bce_dice(o["logit_late_512"], b["y_late"], b["uw"], 8.0)
                + 0.5 * _bce_dice(o["logit_any"], b["y_any"], b["uw"], 9.0)
                + 0.3 * F.cross_entropy(o["scene_logit"].float(), b["scene"], label_smoothing=0.05)
            )
            loss = l_cd
            if args.unaligned:
                al = o["align"]; fg = b["flow_gt"].float(); vg = b["val_gt"].float(); vs = vg.sum().clamp_min(1.0)
                def _ch(p): return (torch.sqrt(((p.float() - fg) ** 2).sum(1, keepdim=True) + 0.25) - 0.5).mul(vg).sum() / vs
                lv32 = corr_volume_bilinear_ce(al["vol32_logits"], fg, vg, R=4, step_px=16.0)
                lv64 = corr_volume_bilinear_ce(al["vol64_logits"], fg - al["flow_coarse"].detach().float(), vg, R=3, step_px=8.0)
                l_al = 0.3 * _ch(al["flow_affine"]) + 0.4 * _ch(al["flow_coarse"]) + 1.0 * _ch(al["flow_ba"]) + 1.2 * lv32 + 1.6 * lv64
                loss = l_cd + (0.50 if ep < 4 else 0.22) * l_al
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step(); sched.step()
            d_ema = min(0.99, (ep * len(tr_loader) + n_b + 1) / (ep * len(tr_loader) + n_b + 12.0))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d_ema).add_(pm, alpha=1.0 - d_ema)
            n_b += 1

        if (ep + 1) in (5, 10, 15, 20, 25, args.epochs) or (ep + 1) >= args.epochs - 3:
            pv, al_med = _predict(ema, va_loader, use_tta=False)
            m = eval_wrcd_metrics(pv, va_names, args.data_dir, thr=0.50)
            f1 = m["pixel"]["F1"]
            is_best = f1 > best_f1
            if is_best:
                best_f1 = f1; best_ep = ep + 1
                torch.save(ema.state_dict(), out_dir / "best.pt")
            print(f"[{tag}] Ep {ep+1:02d}/{args.epochs} ({time.time()-t0:4.1f}s) | al_med={al_med:.2f}px | VAL pix F1={f1:.2f}% IoU={m['pixel']['IoU']:.2f}% | cl F1@5m={m['centerline_5m']['F1']:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    ema.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    pv, al_va = _predict(ema, va_loader, use_tta=True)
    pt, al_te = _predict(ema, te_loader, use_tta=True)

    best_thr, best_vf1 = 0.5, -1.0
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        f1 = eval_wrcd_metrics(pv, va_names, args.data_dir, thr=thr)["pixel"]["F1"]
        if f1 > best_vf1:
            best_vf1, best_thr = f1, thr

    m_val = eval_wrcd_metrics(pv, va_names, args.data_dir, thr=best_thr)
    m_tst = eval_wrcd_metrics(pt, te_names, args.data_dir, thr=best_thr)
    m_tst50 = eval_wrcd_metrics(pt, te_names, args.data_dir, thr=0.50)
    rep = {
        "model": tag, "best_epoch": best_ep, "thr": best_thr,
        "align_val_med_px": al_va, "align_test_med_px": al_te,
        "val": m_val, "test": m_tst, "test_at_050": m_tst50,
    }
    if args.unaligned:
        te_nat_ds = WRCDPairDataset(te_names, args.data_dir, pack_dir, unaligned=False, augment=False)
        te_nat_loader = DataLoader(te_nat_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
        pt_nat, _ = _predict(ema, te_nat_loader, use_tta=True)
        m_nat = eval_wrcd_metrics(pt_nat, te_names, args.data_dir, thr=best_thr)
        rep["test_native_zero_shot"] = m_nat
        print(
            f"[{tag}] ZERO-SHOT NATIVE WRCD (thr={best_thr:.2f}) | "
            f"pix F1={m_nat['pixel']['F1']:.2f}% IoU={m_nat['pixel']['IoU']:.2f}% | "
            f"cl F1@5m={m_nat['centerline_5m']['F1']:.2f}% UT-FAR={m_nat['neg_alarms']['rate_pct']:.2f}%",
            flush=True,
        )
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[{tag}] FINAL (thr={best_thr:.2f}, al_test={al_te:.2f}px) | TEST pix P={m_tst['pixel']['P']:.2f}% R={m_tst['pixel']['R']:.2f}% F1={m_tst['pixel']['F1']:.2f}% IoU={m_tst['pixel']['IoU']:.2f}% | TEST cl F1@5m={m_tst['centerline_5m']['F1']:.2f}% F1@2m={m_tst['centerline_2m']['F1']:.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["enc", "sgac", "all"])
    ap.add_argument("--unaligned", type=int, default=1)
    ap.add_argument("--enc_epochs", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag_suffix", type=str, default="")
    ap.add_argument("--data_dir", type=Path, default=WRCD_DIR)
    ap.add_argument("--out_base", type=Path, default=OUT_BASE)
    args = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if args.stage in ("enc", "all"):
        run_stage_enc(args)
    if args.stage in ("sgac", "all"):
        run_stage_sgac(args)


if __name__ == "__main__":
    main()
