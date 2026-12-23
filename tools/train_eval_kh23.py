"""SGAC-Net Zero-Shot & Few-Shot Cross-Era Evaluation on KH23 (1970s KH-9 -> Modern).

Reproduces the 50-year cross-era benchmark reported in the IEEE TGRS paper on KH23
(strict spatial split: KH-Train9 -> KH-Eval14, minimum inter-split distance 1.81 km):

  - Physical scale: 0.5x (~0.52 m/px), 512x512 Hann-blended sliding windows
    (stride=256, 4-way flip TTA).
  - Stage A (`--stage zs`): Zero-shot transfer from locked WallUnalignedCD checkpoints
    with zero Keyhole training pixels.
  - Stage B (`--stage ft`): Few-shot adaptation strictly on KH-Train9 (9 corridors,
    52 change events) plus 40% cross-sensor simulated replay from WallUnalignedCD
    (12 epochs, 1,200 samples/epoch, effective batch 16, pos_weight=10.0, AdamW cosine,
    EMA 0.990) with self-supervised DS-Align and bidirectional DA-Match.
  - Evaluates blindly on KH-Eval14 (14 corridors, 46 events, 7.27 km) across Direct,
    Pan-Harmonized, and Dual-View fusion modes, reporting Event Recall (Exact & <=10 m),
    Length-Weighted Recall, Relaxed F1/F2 (+-4 px), Centerline Completeness, and
    Flagged Valid Area %.

Usage:
  # Zero-shot + Few-shot adaptation (both SGAC-Net and same-backbone control)
  python tools/train_eval_kh23.py \\
      --kh23_root ./data/WallUnalignedCD_KH23_v1.0/KH23 \\
      --wall_data ./data/WallUnalignedCD_KH23_v1.0/WallUnalignedCD \\
      --stage1_ckpt ./outputs/stage1_wall/best_wall_backbone.pt \\
      --sgac_ckpt ./outputs/sgac_wall/sgac_single_best.pt \\
      --out_dir ./outputs/kh23 --stage all --arches sgac
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.wall_backbone import DINOv3WallEncoder  # noqa: E402
from sgac_net.models.sgac_net import SGACNet, ConvGN, ResGN, warp_b_from_a  # noqa: E402


# ---------------------------------------------------------------------------
# Reproducibility & EMA utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.990):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                self.backup[k] = v.detach().clone()
                v.data.copy_(self.shadow[k].to(dtype=v.dtype, device=v.device))

    def restore(self, model: nn.Module) -> None:
        for k, v in model.named_parameters():
            if k in self.backup:
                v.data.copy_(self.backup[k])
        self.backup = {}


# ---------------------------------------------------------------------------
# KH23 image I/O, radiometric preprocessing, and KH-9 film simulation
# ---------------------------------------------------------------------------

def read_site_images(site_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    kh = np.asarray(Image.open(site_dir / "kh_registered_manual.tif"))
    if kh.ndim == 3:
        kh = kh[:, :, 0]
    kh = kh.astype(np.uint8)
    mod = np.asarray(Image.open(site_dir / "modern_image.tif").convert("RGB")).astype(np.uint8)
    assert kh.shape[:2] == mod.shape[:2], f"Shape mismatch {kh.shape} vs {mod.shape}"
    return kh, mod


def build_valid_mask(kh: np.ndarray, mod: np.ndarray, erode_px: int = 16) -> np.ndarray:
    """Exclude NoData black borders outside the dual-epoch corridor overlap."""
    valid = (kh > 0) & (mod.max(axis=2) > 0)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    valid_u8 = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    if erode_px > 0:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        valid_u8 = cv2.erode(valid_u8, k_er)
    return valid_u8 > 0


def cdf_match_gray(src: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Histogram-match grayscale uint8 `src` to `ref` strictly over valid pixels."""
    if not mask.any():
        return src.copy()
    s_hist = np.bincount(src[mask], minlength=256).astype(np.float64)
    r_hist = np.bincount(ref[mask], minlength=256).astype(np.float64)
    s_cdf = np.cumsum(s_hist)
    r_cdf = np.cumsum(r_hist)
    s_cdf /= max(1.0, s_cdf[-1])
    r_cdf /= max(1.0, r_cdf[-1])
    lut = np.interp(s_cdf, r_cdf, np.arange(256)).round().clip(0, 255).astype(np.uint8)
    out = lut[src]
    out[~mask] = 0
    return out


def prepare_pair(kh: np.ndarray, mod: np.ndarray, valid: np.ndarray, mode: str, scale: float):
    h, w = kh.shape[:2]
    if abs(scale - 1.0) > 1e-4:
        nh = max(64, int(round(h * scale)))
        nw = max(64, int(round(w * scale)))
        kh_s = cv2.resize(kh, (nw, nh), interpolation=cv2.INTER_AREA)
        mod_s = cv2.resize(mod, (nw, nh), interpolation=cv2.INTER_AREA)
        val_s = cv2.resize(valid.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        kh_s, mod_s, val_s = kh, mod, valid

    if mode == "direct":
        img_a = np.repeat(kh_s[:, :, None], 3, axis=2)
        img_b = mod_s
    elif mode == "pan_harmonized":
        mod_pan = (
            0.299 * mod_s[:, :, 0].astype(np.float32)
            + 0.587 * mod_s[:, :, 1].astype(np.float32)
            + 0.114 * mod_s[:, :, 2].astype(np.float32)
        ).round().clip(0, 255).astype(np.uint8)
        kh_m = cdf_match_gray(kh_s, mod_pan, val_s)
        img_a = np.repeat(kh_m[:, :, None], 3, axis=2)
        img_b = np.repeat(mod_pan[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return img_a, img_b, val_s


def _photometric_jitter(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img_u8.astype(np.float32)
    gains = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-16.0, 16.0, size=(1, 1, 3)).astype(np.float32)
    contrast = float(rng.uniform(0.85, 1.18))
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * contrast + mean
    x = x * gains + bias
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


def _simulate_kh9_film(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Physically grounded 1970s KH-9 panchromatic film degradation."""
    x = img_u8.astype(np.float32)
    w = rng.dirichlet([2.0, 3.0, 1.0]).astype(np.float32)
    gray = x[:, :, 0] * w[0] + x[:, :, 1] * w[1] + x[:, :, 2] * w[2]

    h, ww = gray.shape
    if rng.random() < 0.55:
        sf = float(rng.uniform(0.42, 0.78))
        small = cv2.resize(gray, (max(32, int(ww * sf)), max(32, int(h * sf))), interpolation=cv2.INTER_AREA)
        interp = cv2.INTER_CUBIC if rng.random() < 0.5 else cv2.INTER_LINEAR
        gray = cv2.resize(small, (ww, h), interpolation=interp)
    if rng.random() < 0.70:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(rng.uniform(0.5, 1.6)))

    g01 = np.clip(gray / 255.0, 1e-4, 1.0)
    gray = np.power(g01, float(rng.uniform(0.70, 1.45))) * 255.0

    contrast = float(rng.uniform(0.72, 1.32))
    mean = float(gray.mean())
    gray = (gray - mean) * contrast + mean + float(rng.uniform(-22.0, 22.0))
    if rng.random() < 0.30:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, ww, dtype=np.float32)[None, :]
        gray = gray + float(rng.uniform(-16.0, 16.0)) * xx + float(rng.uniform(-16.0, 16.0)) * yy

    noise = rng.normal(0.0, float(rng.uniform(2.5, 11.0)), size=(h, ww)).astype(np.float32)
    if rng.random() < 0.5:
        noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=0.65) * 1.35
    gray = np.clip(gray + noise, 0.0, 255.0).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _to_pan_gray3(img_u8: np.ndarray) -> np.ndarray:
    x = img_u8.astype(np.float32)
    g = (0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]).round().clip(0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def _warp_img_and_mask(img: np.ndarray, mask: np.ndarray, dx: float, dy: float, angle_deg: float = 0.0, scale: float = 1.0):
    h, w = img.shape[:2]
    m_mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    m_mat[0, 2] += dx
    m_mat[1, 2] += dy
    img_s = cv2.warpAffine(img, m_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m_s = cv2.warpAffine(mask, m_mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return img_s, m_s


# ---------------------------------------------------------------------------
# Datasets: WallUnalignedCD cross-sensor replay + KH-Train9 real tiles
# ---------------------------------------------------------------------------

class CrossSensorWallReplayDataset(Dataset):
    """Cross-sensor KH-9 simulated replay reading directly from WallUnalignedCD train split."""

    def __init__(
        self,
        wall_data_root: Path,
        balanced_pos_ratio: float = 0.55,
        epoch_samples: int = 600,
        kh_prob: float = 0.85,
        dual_pan_prob: float = 0.30,
        shift_px: float = 5.5,
        seed: int = 42,
    ):
        self.root = Path(wall_data_root)
        recs = [
            json.loads(line)
            for line in (self.root / "samples_dev.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        train_recs = [r for r in recs if r["split"] == "train"]
        self.pos_ids = [r["id"] for r in train_recs if r.get("is_changed", False)]
        self.neg_ids = [r["id"] for r in train_recs if not r.get("is_changed", False)]
        self.dir_map = {r["id"]: int(r.get("direction", 0)) for r in train_recs}
        self.balanced_pos_ratio = balanced_pos_ratio
        self.epoch_samples = epoch_samples
        self.kh_prob = kh_prob
        self.dual_pan_prob = dual_pan_prob
        self.shift_px = shift_px
        self.seed = seed
        self.epoch = 0
        self.active_ids: list[str] = []
        self.set_epoch(0)

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep
        rng = np.random.default_rng(self.seed + ep * 7919)
        n_pos = int(round(self.epoch_samples * self.balanced_pos_ratio))
        n_neg = self.epoch_samples - n_pos
        p_sel = rng.choice(self.pos_ids, size=n_pos, replace=(n_pos > len(self.pos_ids))).tolist()
        n_sel = rng.choice(self.neg_ids, size=n_neg, replace=(n_neg > len(self.neg_ids))).tolist()
        comb = p_sel + n_sel
        rng.shuffle(comb)
        self.active_ids = comb

    def __len__(self) -> int:
        return len(self.active_ids)

    def __getitem__(self, j: int) -> dict[str, torch.Tensor | int]:
        uid = self.active_ids[j]
        a = np.asarray(Image.open(self.root / "A" / f"{uid}.png").convert("RGB"), dtype=np.uint8)
        b = np.asarray(Image.open(self.root / "B" / f"{uid}.png").convert("RGB"), dtype=np.uint8)
        y_raw = np.asarray(Image.open(self.root / "label_B_eval" / f"{uid}.png"), dtype=np.uint8)
        y = np.where(y_raw == 255, 255, (y_raw > 0).astype(np.uint8)).astype(np.uint8)
        ye = np.zeros_like(y, dtype=np.uint8)
        yl = np.zeros_like(y, dtype=np.uint8)
        if (y == 1).any():
            cl_path = self.root / "centerline_B" / f"{uid}.png"
            if cl_path.is_file():
                cl = np.asarray(Image.open(cl_path), dtype=np.uint8)
                has_e = bool((cl == 1).any())
                has_l = bool((cl == 2).any())
                if has_e and not has_l:
                    ye = (y == 1).astype(np.uint8)
                elif has_l and not has_e:
                    yl = (y == 1).astype(np.uint8)
                elif has_e and has_l:
                    de = cv2.distanceTransform((cl != 1).astype(np.uint8), cv2.DIST_L2, 3)
                    dl = cv2.distanceTransform((cl != 2).astype(np.uint8), cv2.DIST_L2, 3)
                    ye = ((y == 1) & (de <= dl)).astype(np.uint8)
                    yl = ((y == 1) & (dl < de)).astype(np.uint8)
            if not (ye == 1).any() and not (yl == 1).any():
                d = self.dir_map.get(uid, 0)
                if d == 1:
                    ye = (y == 1).astype(np.uint8)
                elif d == 2:
                    yl = (y == 1).astype(np.uint8)
        with np.load(self.root / "train_aux" / f"{uid}.npz") as z:
            la = z["wall_A_nativeA"].astype(np.uint8)
            lb = z["wall_B_nativeB"].astype(np.uint8)

        rng = np.random.default_rng(self.seed + self.epoch * 100000 + j * 31)
        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        if k:
            a, b = np.rot90(a, k), np.rot90(b, k)
            y, ye, yl = np.rot90(y, k), np.rot90(ye, k), np.rot90(yl, k)
            la, lb = np.rot90(la, k), np.rot90(lb, k)
        if flip:
            a, b = a[:, ::-1], b[:, ::-1]
            y, ye, yl = y[:, ::-1], ye[:, ::-1], yl[:, ::-1]
            la, lb = la[:, ::-1], lb[:, ::-1]

        if rng.random() < 0.45:
            s = int(rng.integers(384, 504))
            y0 = int(rng.integers(0, 512 - s + 1))
            x0 = int(rng.integers(0, 512 - s + 1))
            a = cv2.resize(a[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            b = cv2.resize(b[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            ye = cv2.resize(ye[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            yl = cv2.resize(yl[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            la = cv2.resize(la[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            lb = cv2.resize(lb[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)

        if rng.random() < self.kh_prob:
            a = _simulate_kh9_film(a, rng)
            if rng.random() < self.dual_pan_prob:
                b = _to_pan_gray3(_photometric_jitter(b, rng))
            elif rng.random() < 0.55:
                b = _photometric_jitter(b, rng)
        elif rng.random() < 0.60:
            if rng.random() < 0.5:
                a = _photometric_jitter(a, rng)
            else:
                b = _photometric_jitter(b, rng)

        if self.shift_px > 0 and not (y == 1).any() and rng.random() < 0.65:
            dx = float(rng.uniform(-self.shift_px, self.shift_px))
            dy = float(rng.uniform(-self.shift_px, self.shift_px))
            ang = float(rng.uniform(-1.2, 1.2)) if rng.random() < 0.4 else 0.0
            sc = float(rng.uniform(0.985, 1.015)) if rng.random() < 0.4 else 1.0
            b, lb = _warp_img_and_mask(b, lb, dx, dy, angle_deg=ang, scale=sc)
        elif self.shift_px > 0 and (y == 1).any() and rng.random() < 0.30:
            # Perturb A (earlier epoch) rather than B so B-grid change targets (y, ye, yl) remain pixel-aligned
            a, la = _warp_img_and_mask(a, la, float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5)))

        return {
            "a": torch.from_numpy(a.transpose(2, 0, 1).copy()).float().div_(255.0),
            "b": torch.from_numpy(b.transpose(2, 0, 1).copy()).float().div_(255.0),
            "label": torch.from_numpy((y == 1).astype(np.float32))[None],
            "label_early": torch.from_numpy((ye == 1).astype(np.float32))[None],
            "label_late": torch.from_numpy((yl == 1).astype(np.float32))[None],
            "valid": torch.from_numpy((y != 255).astype(np.float32))[None],
            "label_A": torch.from_numpy((la == 1).astype(np.float32))[None],
            "valid_A": torch.from_numpy((la != 255).astype(np.float32))[None],
            "label_B": torch.from_numpy((lb == 1).astype(np.float32))[None],
            "valid_B": torch.from_numpy((lb != 255).astype(np.float32))[None],
            "idx": j,
        }


def _load_mask_resized(path: Path, nw: int, nh: int) -> np.ndarray:
    arr = np.asarray(Image.open(path), dtype=np.uint8)
    if arr.shape != (nh, nw):
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return arr


def _resolve_gt_site_dir(gt_root: Path, site: str) -> Path:
    p = gt_root / site
    return p if p.is_dir() else (gt_root / "sites" / site)


def _rasterize_instance_polygons(gdir: Path, h1: int, w1: int, scale: float, tf_list: list[float] | None = None):
    """Load per-event change polygons in anonymized corridor pixel coordinates (with legacy GeoJSON fallback)."""
    nh = max(64, int(round(h1 * scale)))
    nw = max(64, int(round(w1 * scale)))
    instances = []

    px_path = gdir / "change_gt_polygons_px.json"
    if px_path.is_file():
        data = json.loads(px_path.read_text("utf-8"))
        for ft in data.get("features", []):
            if ft.get("polarity") == "ignore":
                continue
            pts = [[int(round(float(x) * scale)), int(round(float(y) * scale))] for x, y in ft.get("polygon_px", [])]
            mask = np.zeros((nh, nw), dtype=np.uint8)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
            instances.append({
                "instance_uid": ft.get("instance_uid", ""),
                "driver_id": ft.get("driver_id", ""),
                "driver_en": ft.get("driver_en", ""),
                "length_m": float(ft.get("length_m") or 0.0),
                "area_m2": float(ft.get("area_m2") or 0.0),
                "mask": mask > 0,
            })
        return instances

    gj_path = gdir / "change_gt_polygons.geojson"
    if not gj_path.is_file() or tf_list is None:
        raise FileNotFoundError(f"Missing {px_path} (and no fallback GeoJSON/transform) in {gdir}")
    gj = json.loads(gj_path.read_text("utf-8"))
    a, b, c, d, e, f = tf_list
    det = a * e - b * d
    for ft in gj.get("features", []):
        props = ft.get("properties", {})
        if props.get("polarity") == "ignore":
            continue
        geom = ft.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        pts = []
        for x0, y0 in geom["coordinates"][0]:
            dx, dy = float(x0) - c, float(y0) - f
            col = (e * dx - b * dy) / det
            row = (-d * dx + a * dy) / det
            pts.append([int(round(col * scale)), int(round(row * scale))])
        mask = np.zeros((nh, nw), dtype=np.uint8)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
        instances.append({
            "instance_uid": props.get("instance_uid", ""),
            "driver_id": props.get("driver_id", ""),
            "driver_en": props.get("driver_en", ""),
            "length_m": float(props.get("length_m") or 0.0),
            "area_m2": float(props.get("area_m2") or 0.0),
            "mask": mask > 0,
        })
    return instances


def extract_kh23_train_tiles(imagery_root: Path, gt_root: Path, train_sites: list[str], scale: float = 0.5, win: int = 512):
    """Extract 512x512 adaptation tiles strictly from the 9 KH-Train9 corridors."""
    pos_tiles, neg_wall_tiles, neg_bg_tiles = [], [], []
    print(f"[KH23] Extracting training tiles from {len(train_sites)} KH-Train9 corridors:", flush=True)
    for site in train_sites:
        sdir = imagery_root / site
        gdir = _resolve_gt_site_dir(gt_root, site)
        kh, mod = read_site_images(sdir)
        h, w = kh.shape[:2]
        nh, nw = max(win, int(round(h * scale))), max(win, int(round(w * scale)))
        kh_s = cv2.resize(kh, (nw, nh), interpolation=cv2.INTER_AREA)
        mod_s = cv2.resize(mod, (nw, nh), interpolation=cv2.INTER_AREA)

        y_map = _load_mask_resized(gdir / "binary_change_0_1_255.png", nw, nh)
        la_map = _load_mask_resized(gdir / "wall_kh_mask_0_1_255.png", nw, nh)
        lb_map = _load_mask_resized(gdir / "wall_modern_mask_0_1_255.png", nw, nh)
        val_s = _load_mask_resized(gdir / "valid_overlap_mask.png", nw, nh) > 0
        y_map[~val_s] = 255

        chg_bool = (y_map == 1)
        if chg_bool.any():
            dil = cv2.dilate(chg_bool.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            y_map[dil & (~chg_bool) & val_s] = 255

        mod_pan = (
            0.299 * mod_s[:, :, 0].astype(np.float32)
            + 0.587 * mod_s[:, :, 1].astype(np.float32)
            + 0.114 * mod_s[:, :, 2].astype(np.float32)
        ).round().clip(0, 255).astype(np.uint8)
        kh_pan = cdf_match_gray(kh_s, mod_pan, val_s)

        def crop_tile(cx: int, cy: int):
            x0 = int(np.clip(cx - win // 2, 0, max(0, nw - win)))
            y0 = int(np.clip(cy - win // 2, 0, max(0, nh - win)))
            if val_s[y0:y0 + win, x0:x0 + win].mean() < 0.25:
                return None
            return {
                "kh": kh_s[y0:y0 + win, x0:x0 + win].copy(),
                "kh_pan": kh_pan[y0:y0 + win, x0:x0 + win].copy(),
                "mod": mod_s[y0:y0 + win, x0:x0 + win].copy(),
                "mod_pan": mod_pan[y0:y0 + win, x0:x0 + win].copy(),
                "y": y_map[y0:y0 + win, x0:x0 + win].copy(),
                "la": la_map[y0:y0 + win, x0:x0 + win].copy(),
                "lb": lb_map[y0:y0 + win, x0:x0 + win].copy(),
            }

        n_cc, cc_lab, cc_stats, cc_cent = cv2.connectedComponentsWithStats(chg_bool.astype(np.uint8), connectivity=8)
        offsets = [(0, 0), (-110, -70), (110, 70), (-70, 110), (70, -110)]
        n_pos_site = 0
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            cx, cy = int(round(cc_cent[cid][0])), int(round(cc_cent[cid][1]))
            ys_c, xs_c = np.where(cc_lab == cid)
            pts_sample = [(cx, cy)]
            if len(xs_c) > 300:
                pts_sample.extend([(int(xs_c[0]), int(ys_c[0])), (int(xs_c[-1]), int(ys_c[-1]))])
            for px_c, py_c in pts_sample:
                for ox, oy in offsets[: (5 if area >= 120 else 3)]:
                    t = crop_tile(px_c + ox, py_c + oy)
                    if t is not None and (t["y"] == 1).sum() >= 15:
                        pos_tiles.append(t)
                        n_pos_site += 1

        intact = (la_map == 1) & (lb_map == 1) & (y_map == 0) & val_s
        n_nw_site = n_bg_site = 0
        for y0 in range(0, max(1, nh - win + 1), 256):
            for x0 in range(0, max(1, nw - win + 1), 256):
                if val_s[y0:y0 + win, x0:x0 + win].mean() < 0.45:
                    continue
                ysub = y_map[y0:y0 + win, x0:x0 + win]
                if (ysub == 1).any():
                    continue
                int_px = int(intact[y0:y0 + win, x0:x0 + win].sum())
                tile = {
                    "kh": kh_s[y0:y0 + win, x0:x0 + win].copy(),
                    "kh_pan": kh_pan[y0:y0 + win, x0:x0 + win].copy(),
                    "mod": mod_s[y0:y0 + win, x0:x0 + win].copy(),
                    "mod_pan": mod_pan[y0:y0 + win, x0:x0 + win].copy(),
                    "y": ysub.copy(),
                    "la": la_map[y0:y0 + win, x0:x0 + win].copy(),
                    "lb": lb_map[y0:y0 + win, x0:x0 + win].copy(),
                }
                if int_px >= 250:
                    neg_wall_tiles.append(tile)
                    n_nw_site += 1
                elif int_px == 0 and not (tile["la"] == 1).any() and not (tile["lb"] == 1).any() and n_bg_site < 20:
                    neg_bg_tiles.append(tile)
                    n_bg_site += 1
        print(f"  {site[:26]:26s} | pos={n_pos_site:3d} intact_neg={n_nw_site:2d} bg={n_bg_site:2d}", flush=True)

    print(f"[KH23] Tile pool: pos={len(pos_tiles)}, intact_neg={len(neg_wall_tiles)}, bg={len(neg_bg_tiles)}", flush=True)
    return pos_tiles, neg_wall_tiles, neg_bg_tiles


class KH23HighRecallDataset(Dataset):
    """60% real KH-Train9 tiles (55% pos / 30% intact-neg / 15% bg) + 40% WallUnalignedCD KH-sim replay."""

    def __init__(self, pos_tiles, neg_wall_tiles, neg_bg_tiles, replay_ds, epoch_samples: int = 1200, seed: int = 42):
        self.pos_tiles = pos_tiles
        self.neg_wall_tiles = neg_wall_tiles
        self.neg_bg_tiles = neg_bg_tiles
        self.replay_ds = replay_ds
        self.epoch_samples = epoch_samples
        self.seed = seed
        self.epoch = 0
        self.plan: list[tuple[str, int]] = []
        self.set_epoch(0)

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep
        self.replay_ds.set_epoch(ep + 200)
        rng = np.random.default_rng(self.seed + ep * 3571)
        n_kh = int(round(self.epoch_samples * 0.60))
        n_gw = self.epoch_samples - n_kh
        n_kh_pos = int(round(n_kh * 0.55))
        n_kh_nw = int(round(n_kh * 0.30))
        n_kh_bg = n_kh - n_kh_pos - n_kh_nw

        plan: list[tuple[str, int]] = []
        for _ in range(n_kh_pos):
            plan.append(("kh_pos", int(rng.integers(len(self.pos_tiles)))))
        for _ in range(n_kh_nw):
            plan.append(("kh_nw", int(rng.integers(len(self.neg_wall_tiles)))))
        for _ in range(n_kh_bg):
            if self.neg_bg_tiles:
                plan.append(("kh_bg", int(rng.integers(len(self.neg_bg_tiles)))))
            else:
                plan.append(("kh_nw", int(rng.integers(len(self.neg_wall_tiles)))))
        for k in range(n_gw):
            plan.append(("gw", k % len(self.replay_ds)))
        rng.shuffle(plan)
        self.plan = plan

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, idx: int):
        kind, sub_i = self.plan[idx]
        if kind == "gw":
            return self.replay_ds[sub_i]

        pool = self.pos_tiles if kind == "kh_pos" else (self.neg_wall_tiles if kind == "kh_nw" else self.neg_bg_tiles)
        t = pool[sub_i]
        rng = np.random.default_rng(self.seed + self.epoch * 99991 + idx * 17)

        if rng.random() < 0.70:
            a = np.repeat(t["kh"][:, :, None], 3, axis=2)
            b = t["mod"].copy()
        else:
            a = np.repeat(t["kh_pan"][:, :, None], 3, axis=2)
            b = np.repeat(t["mod_pan"][:, :, None], 3, axis=2)

        y, la, lb = t["y"].copy(), t["la"].copy(), t["lb"].copy()
        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        if k:
            a, b, y, la, lb = np.rot90(a, k), np.rot90(b, k), np.rot90(y, k), np.rot90(la, k), np.rot90(lb, k)
        if flip:
            a, b, y, la, lb = a[:, ::-1], b[:, ::-1], y[:, ::-1], la[:, ::-1], lb[:, ::-1]

        if rng.random() < 0.45:
            s = int(rng.integers(400, 504))
            y0 = int(rng.integers(0, 512 - s + 1))
            x0 = int(rng.integers(0, 512 - s + 1))
            a = cv2.resize(a[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            b = cv2.resize(b[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            la = cv2.resize(la[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)
            lb = cv2.resize(lb[y0:y0 + s, x0:x0 + s], (512, 512), interpolation=cv2.INTER_NEAREST)

        if rng.random() < 0.65:
            af = a.astype(np.float32)
            a = np.clip((af - af.mean()) * float(rng.uniform(0.80, 1.22)) + af.mean() + float(rng.uniform(-16.0, 16.0)), 0, 255).astype(np.uint8)
        if rng.random() < 0.50:
            bf = b.astype(np.float32)
            b = np.clip((bf - bf.mean()) * float(rng.uniform(0.86, 1.15)) + bf.mean() + float(rng.uniform(-12.0, 12.0)), 0, 255).astype(np.uint8)

        if kind != "kh_pos" and rng.random() < 0.55:
            m_mat = np.float32([[1.0, 0.0, float(rng.uniform(-5.0, 5.0))], [0.0, 1.0, float(rng.uniform(-5.0, 5.0))]])
            b = cv2.warpAffine(b, m_mat, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            lb = cv2.warpAffine(lb, m_mat, (512, 512), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

        return {
            "a": torch.from_numpy(a.transpose(2, 0, 1).copy()).float().div_(255.0),
            "b": torch.from_numpy(b.transpose(2, 0, 1).copy()).float().div_(255.0),
            "label": torch.from_numpy((y == 1).astype(np.float32))[None],
            "label_early": torch.from_numpy((y == 1).astype(np.float32))[None],
            "label_late": torch.zeros((1, y.shape[0], y.shape[1]), dtype=torch.float32),
            "valid": torch.from_numpy((y != 255).astype(np.float32))[None],
            "label_A": torch.from_numpy((la == 1).astype(np.float32))[None],
            "valid_A": torch.from_numpy((la != 255).astype(np.float32))[None],
            "label_B": torch.from_numpy((lb == 1).astype(np.float32))[None],
            "valid_B": torch.from_numpy((lb != 255).astype(np.float32))[None],
            "idx": -1,
        }


# ---------------------------------------------------------------------------
# End-to-end KH23 wrapper models (SGAC-Net & same-backbone DINOv3-SiamUNet)
# ---------------------------------------------------------------------------

class DINOv3SiamUNet(nn.Module):
    def __init__(self, sem_dim: int = 128, f_dim: int = 64):
        super().__init__()
        self.enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
        self.enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
        self.enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))
        self.bot = nn.Sequential(ConvGN(160 * 3, 160, 3, 1), ResGN(160))
        self.dec64 = nn.Sequential(ConvGN(160 + 96 * 3, 96, 3, 1), ResGN(96))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 3, 64, 3, 1), ResGN(64))
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, sem_a, sem_b, f_a, f_b, rgb_a, rgb_b):
        ra, rb = F.avg_pool2d(rgb_a, 2), F.avg_pool2d(rgb_b, 2)
        e128_a = self.enc128(torch.cat([f_a, ra], dim=1))
        e128_b = self.enc128(torch.cat([f_b, rb], dim=1))
        e64_a, e64_b = self.enc64(e128_a), self.enc64(e128_b)
        e32_a = self.enc32(torch.cat([e64_a, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        e32_b = self.enc32(torch.cat([e64_b, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        b32 = self.bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], dim=1))
        d64 = self.dec64(torch.cat([F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()], dim=1))
        d128 = self.dec128(torch.cat([F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()], dim=1))
        return self.head(d128)


class PlainDINOv3SiamUNet512(nn.Module):
    def __init__(self, sem_dim: int = 128, f_dim: int = 64):
        super().__init__()
        self.enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
        self.enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
        self.enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))
        self.bot = nn.Sequential(ConvGN(160 * 3, 160, 3, 1), ResGN(160))
        self.dec64 = nn.Sequential(ConvGN(160 + 96 * 3, 96, 3, 1), ResGN(96))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 3, 64, 3, 1), ResGN(64))
        self.head128 = nn.Conv2d(64, 1, 1)
        self.up256 = nn.Sequential(ConvGN(64, 48, 3, 1), ResGN(48))
        self.up512 = nn.Sequential(ConvGN(48, 32, 3, 1), ResGN(32))
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, sem_a, sem_b, f_a, f_b, rgb_a, rgb_b):
        ra, rb = F.avg_pool2d(rgb_a, 2), F.avg_pool2d(rgb_b, 2)
        e128_a = self.enc128(torch.cat([f_a, ra], dim=1))
        e128_b = self.enc128(torch.cat([f_b, rb], dim=1))
        e64_a, e64_b = self.enc64(e128_a), self.enc64(e128_b)
        e32_a = self.enc32(torch.cat([e64_a, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        e32_b = self.enc32(torch.cat([e64_b, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        b32 = self.bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], dim=1))
        d64 = self.dec64(torch.cat([F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()], dim=1))
        d128 = self.dec128(torch.cat([F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()], dim=1))
        h256 = self.up256(F.interpolate(d128, (256, 256), mode="bilinear", align_corners=False))
        h512 = self.up512(F.interpolate(h256, (512, 512), mode="bilinear", align_corners=False))
        return {"logit_any": self.head128(d128), "logit_any_512": self.head(h512)}


class EndToEndKHModel(nn.Module):
    def __init__(
        self,
        arch: str,
        dino_dir: str,
        hf_dir: str,
        stage1_ckpt: Path,
        dec_ckpt: Path,
        out_res: int = 128,
        unfreeze_last_n: int = 4,
        init_flow_gate: float | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.out_res = out_res
        self.encoder = DINOv3WallEncoder(dino_dir, hf_dir, unfreeze_last_n=unfreeze_last_n)
        ck1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        sd1 = ck1["model"] if isinstance(ck1, dict) and "model" in ck1 else ck1
        missing1, unexp1 = self.encoder.load_state_dict(sd1, strict=False)
        print(f"  [Load Stage1] missing={len(missing1)} unexp={len(unexp1)}", flush=True)

        ck2 = torch.load(dec_ckpt, map_location="cpu", weights_only=False)
        sd2 = ck2["model"] if isinstance(ck2, dict) and "model" in ck2 else ck2

        if arch == "sgac":
            max_p = 48.0 if out_res == 128 else 16.0
            max_f = 20.0 if out_res == 128 else 8.0
            self.decoder = SGACNet(
                sem_dim=128, f_dim=64, out_res=out_res, use_aligner=True,
                max_persp_px=max_p, max_fine_px=max_f,
            )
            missing2, unexp2 = self.decoder.load_state_dict(sd2, strict=False)
            print(f"  [Load SGAC out_res={out_res}] missing={len(missing2)} unexp={len(unexp2)}", flush=True)
            if init_flow_gate is not None:
                nn.init.constant_(self.decoder.flow_gate_logit, float(init_flow_gate))
            elif "flow_gate_logit" in missing2:
                nn.init.constant_(self.decoder.flow_gate_logit, 10.0)
        elif arch == "dinov3_ctrl":
            if out_res == 128:
                self.decoder = DINOv3SiamUNet(sem_dim=128, f_dim=64)
                self.decoder.load_state_dict(sd2, strict=True)
            else:
                self.decoder = PlainDINOv3SiamUNet512(sem_dim=128, f_dim=64)
                mapped = {("head128." + k[5:] if k.startswith("head.") else k): v for k, v in sd2.items()}
                self.decoder.load_state_dict(mapped, strict=False)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, im1: torch.Tensor, im2: torch.Tensor, detach_flow: bool = False):
        bsz = im1.shape[0]
        enc = self.encoder(torch.cat([im1, im2], dim=0))
        sem_a, sem_b = enc["sem"][:bsz], enc["sem"][bsz:]
        f_a, f_b = enc["f"][:bsz], enc["f"][bsz:]
        sa_logit, sb_logit = enc["wall_logit"][:bsz], enc["wall_logit"][bsz:]
        sa, sb = torch.sigmoid(sa_logit), torch.sigmoid(sb_logit)
        oa, ob = enc["orient_xy"][:bsz], enc["orient_xy"][bsz:]
        ra, rb = F.avg_pool2d(im1, 2), F.avg_pool2d(im2, 2)

        if self.arch == "sgac":
            out = self.decoder(sem_a, sem_b, f_a, f_b, sa, sb, oa, ob, ra, rb, detach_flow=detach_flow)
            out.update({"sem_a": sem_a, "sem_b": sem_b, "sa_logit": sa_logit, "sb_logit": sb_logit, "ori_a": oa, "ori_b": ob})
            return out
        if self.out_res == 128:
            return {"logit_any": self.decoder(sem_a, sem_b, f_a, f_b, ra, rb), "sa_logit": sa_logit, "sb_logit": sb_logit}
        out = self.decoder(sem_a, sem_b, f_a, f_b, ra, rb)
        out.update({"sa_logit": sa_logit, "sb_logit": sb_logit})
        return out


# ---------------------------------------------------------------------------
# Losses, sliding-window TTA inference, and KH-Eval14 evaluation
# ---------------------------------------------------------------------------

def compute_gpu_orientation_target(mask_512: torch.Tensor):
    fg = F.avg_pool2d(mask_512.float(), 4)
    wmask = fg > 0.20
    s = F.avg_pool2d(F.avg_pool2d(fg, 3, stride=1, padding=1), 3, stride=1, padding=1)
    dev = fg.device
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    gx, gy = F.conv2d(s, kx, padding=1), F.conv2d(s, ky, padding=1)
    jxx = F.avg_pool2d(gx * gx, 5, stride=1, padding=2)
    jyy = F.avg_pool2d(gy * gy, 5, stride=1, padding=2)
    jxy = F.avg_pool2d(gx * gy, 5, stride=1, padding=2)
    two_phi = torch.atan2(2.0 * jxy, jxx - jyy + 1e-8)
    coh = torch.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy + 1e-10) / (jxx + jyy + 1e-5)
    return torch.cat([-torch.cos(two_phi), -torch.sin(two_phi)], dim=1), (wmask & (coh > 0.25)).float()


def masked_bce_dice(logit: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, pos_weight: float = 10.0):
    t, v = target.float(), valid.float()
    if logit.shape[-2:] != t.shape[-2:]:
        t = (F.interpolate(t, size=logit.shape[-2:], mode="area") > 0.20).float()
        v = (F.interpolate(v, size=logit.shape[-2:], mode="area") > 0.50).float()
    w = v * (1.0 + (pos_weight - 1.0) * (t > 0.5).float())
    l_bce = (F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
    pr, tg = torch.sigmoid(logit.float()) * v, t * v
    l_dice = 1.0 - (2.0 * (pr * tg).sum() + 1.0) / (pr.sum() + tg.sum() + 1.0)
    return l_bce + l_dice


def hann_2d(win: int = 512) -> np.ndarray:
    h = np.hanning(win).astype(np.float32)
    return np.maximum(np.outer(h, h), 0.05)


def make_positions(length: int, win: int = 512, stride: int = 256) -> list[int]:
    if length <= win:
        return [0]
    pos = list(range(0, length - win + 1, stride))
    if pos[-1] != length - win:
        pos.append(length - win)
    return pos


@torch.inference_mode()
def infer_site_e2e(model: EndToEndKHModel, img_a_u8: np.ndarray, img_b_u8: np.ndarray, val_s: np.ndarray,
                   win: int = 512, stride: int = 256, batch_size: int = 4, tta: bool = True):
    h, w = img_a_u8.shape[:2]
    pad_h, pad_w = max(0, win - h), max(0, win - w)
    if pad_h > 0 or pad_w > 0:
        img_a = np.pad(img_a_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        img_b = np.pad(img_b_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        valid_p = np.pad(val_s, ((0, pad_h), (0, pad_w)), mode="constant")
    else:
        img_a, img_b, valid_p = img_a_u8, img_b_u8, val_s
    hp, wp = img_a.shape[:2]
    coords = [(y, x) for y in make_positions(hp, win, stride) for x in make_positions(wp, win, stride)
              if valid_p[y:y + win, x:x + win].sum() >= 512]

    w2d = hann_2d(win)
    acc_any = np.zeros((hp, wp), dtype=np.float32)
    acc_early = np.zeros((hp, wp), dtype=np.float32) if model.arch == "sgac" else None
    acc_wa = np.zeros((hp, wp), dtype=np.float32)
    acc_wb = np.zeros((hp, wp), dtype=np.float32)
    wsum = np.zeros((hp, wp), dtype=np.float32)

    model.eval()
    dev = next(model.parameters()).device
    key_any = "logit_any_512" if model.out_res == 512 else "logit_any"
    key_early = "logit_early_512" if model.out_res == 512 else "logit_early"

    def _to_512(t: torch.Tensor) -> torch.Tensor:
        if t.shape[-2:] != (win, win):
            t = F.interpolate(t.float(), size=(win, win), mode="bilinear", align_corners=False)
        return torch.sigmoid(t.float())[:, 0]

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        ta = torch.stack([torch.from_numpy(img_a[y:y + win, x:x + win].transpose(2, 0, 1).copy()).float().div_(255.0)
                          for y, x in chunk], dim=0).to(dev, non_blocking=True)
        tb = torch.stack([torch.from_numpy(img_b[y:y + win, x:x + win].transpose(2, 0, 1).copy()).float().div_(255.0)
                          for y, x in chunk], dim=0).to(dev, non_blocking=True)

        flips_list = ([], [-1], [-2], [-2, -1]) if tta else ([],)
        p_any_sum = p_early_sum = p_wa_sum = p_wb_sum = None
        for flips in flips_list:
            fa = torch.flip(ta, flips) if flips else ta
            fb = torch.flip(tb, flips) if flips else tb
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(fa, fb)
            pa, pwa, pwb = _to_512(out[key_any]), _to_512(out["sa_logit"]), _to_512(out["sb_logit"])
            if flips:
                pa, pwa, pwb = torch.flip(pa, flips), torch.flip(pwa, flips), torch.flip(pwb, flips)
            p_any_sum = pa if p_any_sum is None else (p_any_sum + pa)
            p_wa_sum = pwa if p_wa_sum is None else (p_wa_sum + pwa)
            p_wb_sum = pwb if p_wb_sum is None else (p_wb_sum + pwb)
            if model.arch == "sgac":
                pe = _to_512(out[key_early])
                if flips:
                    pe = torch.flip(pe, flips)
                p_early_sum = pe if p_early_sum is None else (p_early_sum + pe)

        nf = float(len(flips_list))
        pa_np, pwa_np, pwb_np = (p_any_sum / nf).cpu().numpy(), (p_wa_sum / nf).cpu().numpy(), (p_wb_sum / nf).cpu().numpy()
        pe_np = (p_early_sum / nf).cpu().numpy() if p_early_sum is not None else None
        for j, (y, x) in enumerate(chunk):
            acc_any[y:y + win, x:x + win] += pa_np[j] * w2d
            acc_wa[y:y + win, x:x + win] += pwa_np[j] * w2d
            acc_wb[y:y + win, x:x + win] += pwb_np[j] * w2d
            if acc_early is not None:
                acc_early[y:y + win, x:x + win] += pe_np[j] * w2d
            wsum[y:y + win, x:x + win] += w2d

    denom = np.maximum(wsum[:h, :w], 1e-6)
    vm = val_s.astype(np.float32)
    res = {
        "prob_any": np.clip((acc_any[:h, :w] / denom) * vm, 0.0, 1.0).astype(np.float32),
        "prob_wa": np.clip((acc_wa[:h, :w] / denom) * vm, 0.0, 1.0).astype(np.float32),
        "prob_wb": np.clip((acc_wb[:h, :w] / denom) * vm, 0.0, 1.0).astype(np.float32),
    }
    if acc_early is not None:
        res["prob_early"] = np.clip((acc_early[:h, :w] / denom) * vm, 0.0, 1.0).astype(np.float32)
    return res


def infer_eval14(model: EndToEndKHModel, imagery_root: Path, eval_sites: list[str], mode: str,
                 out_dir: Path, scale: float = 0.5, batch_size: int = 4, tta: bool = True,
                 overwrite: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    for site in eval_sites:
        npz_path = out_dir / f"{site}.npz"
        if npz_path.exists() and not overwrite:
            continue
        kh, mod_rgb = read_site_images(imagery_root / site)
        valid_1x = build_valid_mask(kh, mod_rgb, erode_px=16)
        img_a, img_b, val_s = prepare_pair(kh, mod_rgb, valid_1x, mode=mode, scale=scale)
        res = infer_site_e2e(model, img_a, img_b, val_s, batch_size=batch_size, tta=tta)
        save_d = {
            "prob_u8": (res["prob_any"] * 255.0).round().clip(0, 255).astype(np.uint8),
            "prob_wa_u8": (res["prob_wa"] * 255.0).round().clip(0, 255).astype(np.uint8),
            "prob_wb_u8": (res["prob_wb"] * 255.0).round().clip(0, 255).astype(np.uint8),
        }
        if "prob_early" in res:
            save_d["prob_early_u8"] = (res["prob_early"] * 255.0).round().clip(0, 255).astype(np.uint8)
        np.savez_compressed(npz_path, **save_d)


def build_eval_gt_cache(gt_root: Path, eval_sites: list[str], manifest_by_site: dict, scale: float = 0.5):
    cache = {}
    for site in eval_sites:
        gdir = _resolve_gt_site_dir(gt_root, site)
        m = manifest_by_site[site]
        meta = json.loads((gdir / "meta.json").read_text("utf-8"))
        h1, w1 = int(m["height"]), int(m["width"])
        nh, nw = max(64, int(round(h1 * scale))), max(64, int(round(w1 * scale)))
        gt_bin = _load_mask_resized(gdir / "binary_change_0_1_255.png", nw, nh)
        valid = (_load_mask_resized(gdir / "valid_overlap_mask.png", nw, nh) > 0) & (gt_bin != 255)
        gt_pos = (gt_bin == 1) & valid
        px_m = float(m["px_m"]) / scale
        r10 = max(3, int(round(10.0 / px_m)))
        k10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r10 + 1, 2 * r10 + 1))

        instances = _rasterize_instance_polygons(gdir, h1, w1, scale, tf_list=meta.get("transform"))
        for inst in instances:
            inst["mask_val"] = inst["mask"] & valid
            inst["mask_10m"] = (cv2.dilate(inst["mask_val"].astype(np.uint8), k10) > 0) & valid
        cache[site] = {
            "valid": valid,
            "gt_pos": gt_pos,
            "gt_skel": skeletonize(gt_pos) if gt_pos.any() else np.zeros((nh, nw), dtype=bool),
            "instances": instances,
            "nh": nh,
            "nw": nw,
        }
    return cache


def evaluate_prob_maps(gt_cache: dict, eval_sites: list[str], dir_direct: Path, dir_pan: Path | None = None,
                       fusion: str = "single", prob_key: str = "prob_u8",
                       thresholds=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)):
    k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    probs = {}
    for site in eval_sites:
        d1 = np.load(dir_direct / f"{site}.npz")
        p = d1[prob_key].astype(np.float32) / 255.0
        if fusion == "max" and dir_pan is not None:
            p2 = np.load(dir_pan / f"{site}.npz")[prob_key].astype(np.float32) / 255.0
            p = np.maximum(p, p2)
        nh, nw = gt_cache[site]["nh"], gt_cache[site]["nw"]
        if p.shape != (nh, nw):
            p = cv2.resize(p, (nw, nh), interpolation=cv2.INTER_LINEAR)
        probs[site] = p

    sweep = []
    for thr in thresholds:
        tp = fp = fn = rtp4_p = rtp4_g = pred_tot = gt_tot = cl_hit = cl_tot = valid_tot = 0
        inst_tot = inst_hit_ex = inst_hit_10m = 0
        len_tot = len_hit_10m = 0.0
        for site in eval_sites:
            c = gt_cache[site]
            v, gt = c["valid"], c["gt_pos"]
            pred = (probs[site] >= thr) & v
            tp += int((pred & gt).sum())
            fp += int((pred & (~gt)).sum())
            fn += int(((~pred) & gt).sum())
            pred_tot += int(pred.sum())
            gt_tot += int(gt.sum())
            valid_tot += int(v.sum())

            pred_d4 = cv2.dilate(pred.astype(np.uint8), k4) > 0
            gt_d4 = cv2.dilate(gt.astype(np.uint8), k4) > 0
            rtp4_g += int((gt & pred_d4).sum())
            rtp4_p += int((pred & gt_d4).sum())
            cl_tot += int(c["gt_skel"].sum())
            cl_hit += int((c["gt_skel"] & pred_d4).sum())

            for inst in c["instances"]:
                mv, m10 = inst["mask_val"], inst["mask_10m"]
                ov_ex = int((pred & mv).sum())
                ov_10 = int((pred & m10).sum())
                hit_ex = (ov_ex >= 8) or (ov_ex / max(1, int(mv.sum())) >= 0.08)
                hit_10 = (ov_10 >= 12) or hit_ex
                inst_tot += 1
                len_tot += inst["length_m"]
                if hit_ex:
                    inst_hit_ex += 1
                if hit_10:
                    inst_hit_10m += 1
                    len_hit_10m += inst["length_m"]

        eps = 1e-10
        r4_p = rtp4_p / (pred_tot + eps)
        r4_r = rtp4_g / (gt_tot + eps)
        sweep.append({
            "thr": thr,
            "event_tot": inst_tot,
            "event_hit_exact": inst_hit_ex,
            "event_rec_exact": round(inst_hit_ex / max(1, inst_tot), 4),
            "event_hit_10m": inst_hit_10m,
            "event_rec_10m": round(inst_hit_10m / max(1, inst_tot), 4),
            "len_rec_10m": round(len_hit_10m / max(1e-6, len_tot), 4),
            "relax4_prec": round(r4_p, 4),
            "relax4_rec": round(r4_r, 4),
            "relax4_f1": round(2 * r4_p * r4_r / (r4_p + r4_r + eps), 4),
            "relax4_f2": round(5 * r4_p * r4_r / (4 * r4_p + r4_r + eps), 4),
            "cl_comp": round(cl_hit / max(1, cl_tot), 4),
            "flagged_area_pct": round(100.0 * pred_tot / max(1, valid_tot), 3),
        })
    return sweep


def train_kh23_model(arch: str, model: EndToEndKHModel, train_ds: KH23HighRecallDataset, out_ckpt: Path,
                     epochs: int = 12, micro_batch: int = 2, eff_batch: int = 16,
                     lr_vit: float = 2.0e-5, lr_head: float = 1.5e-4, pos_weight: float = 10.0, seed: int = 42):
    seed_everything(seed)
    dev = next(model.parameters()).device
    accum = max(1, eff_batch // micro_batch)
    vit_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" in n]
    other_p = [p for n, p in model.named_parameters() if p.requires_grad and "encoder.backbone" not in n]
    opt = torch.optim.AdamW([
        {"params": vit_p, "lr": lr_vit, "weight_decay": 0.01},
        {"params": other_p, "lr": lr_head, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(train_ds) / eff_batch), eta_min=1e-6)
    ema = ModelEMA(model, decay=0.990)

    history = []
    for ep in range(epochs):
        t0 = time.time()
        train_ds.set_epoch(ep)
        loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        acc_tot = acc_cd = acc_wall = acc_al = 0.0
        n_b = len(loader)
        detach_flow = (ep < 2)

        for i, batch in enumerate(loader):
            a, b = batch["a"].to(dev, non_blocking=True), batch["b"].to(dev, non_blocking=True)
            y, v = batch["label"].to(dev, non_blocking=True), batch["valid"].to(dev, non_blocking=True)
            la, va = batch["label_A"].to(dev, non_blocking=True), batch["valid_A"].to(dev, non_blocking=True)
            lb, vb = batch["label_B"].to(dev, non_blocking=True), batch["valid_B"].to(dev, non_blocking=True)

            y_early = batch["label_early"].to(dev, non_blocking=True)
            y_late = batch["label_late"].to(dev, non_blocking=True)

            has_e = (y_early * v).flatten(1).sum(dim=1) > 16.0
            has_l = (y_late * v).flatten(1).sum(dim=1) > 16.0
            has_y = (y * v).flatten(1).sum(dim=1) > 16.0
            sc = torch.zeros(a.shape[0], dtype=torch.long, device=dev)
            sc = torch.where(has_e & (~has_l), torch.ones_like(sc), sc)
            sc = torch.where((~has_e) & has_l, torch.full_like(sc, 2), sc)
            sc = torch.where(has_e & has_l, torch.full_like(sc, 3), sc)
            sc = torch.where(has_y & (~has_e) & (~has_l), torch.ones_like(sc), sc)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(a, b, detach_flow=detach_flow)

            l_wall = 0.5 * (masked_bce_dice(out["sa_logit"], la, va, pos_weight=3.0) + masked_bce_dice(out["sb_logit"], lb, vb, pos_weight=3.0))
            if arch == "sgac":
                l_cd = (
                    1.00 * masked_bce_dice(out["logit_any_512"], y, v, pos_weight=pos_weight)
                    + 0.35 * masked_bce_dice(out["logit_early_512"], y_early, v, pos_weight=pos_weight)
                    + 0.15 * masked_bce_dice(out["logit_late_512"], y_late, v, pos_weight=pos_weight)
                    + 0.20 * masked_bce_dice(out["logit_any"], y, v, pos_weight=pos_weight)
                    + 0.10 * F.cross_entropy(out["scene_logit"].float(), sc, label_smoothing=0.05)
                )
                oa_gt, oma = compute_gpu_orientation_target(la * va)
                ob_gt, omb = compute_gpu_orientation_target(lb * vb)
                l_oa = ((1.0 - (out["ori_a"].float() * oa_gt).sum(dim=1, keepdim=True)) * oma).sum() / oma.sum().clamp_min(1.0)
                l_ob = ((1.0 - (out["ori_b"].float() * ob_gt).sum(dim=1, keepdim=True)) * omb).sum() / omb.sum().clamp_min(1.0)
                l_wall = l_wall + 0.10 * (l_oa + l_ob)

                fl = out["flow_ba"].float()
                unch32 = ((F.avg_pool2d(y, 16) < 0.05) & (F.avg_pool2d(v, 16) > 0.70)).float()
                sem_aw = warp_b_from_a(out["sem_a"].detach().float(), fl)
                c_sem = (F.normalize(out["sem_b"].detach().float(), dim=1) * F.normalize(sem_aw, dim=1)).sum(dim=1, keepdim=True)
                l_cos = ((1.0 - c_sem) * unch32).sum() / unch32.sum().clamp_min(1.0)
                l_tv = (fl[:, :, 1:, :] - fl[:, :, :-1, :]).abs().mean() + (fl[:, :, :, 1:] - fl[:, :, :, :-1]).abs().mean()
                l_mag = (fl.square().sum(dim=1).sqrt()).mean() / 16.0
                l_al = 0.06 * l_cos + 0.015 * l_tv + 0.005 * l_mag
                loss = l_cd + 0.35 * l_wall + l_al
            else:
                l_cd = 1.00 * masked_bce_dice(out["logit_any_512"], y, v, pos_weight=pos_weight) + 0.20 * masked_bce_dice(out["logit_any"], y, v, pos_weight=pos_weight)
                l_al = l_cd.new_tensor(0.0)
                loss = l_cd + 0.35 * l_wall

            (loss / accum).backward()
            acc_tot += float(loss.detach())
            acc_cd += float(l_cd.detach())
            acc_wall += float(l_wall.detach())
            acc_al += float(l_al.detach())
            if (i + 1) % accum == 0 or (i + 1) == n_b:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

        rec = {"epoch": ep + 1, "loss": round(acc_tot / n_b, 4), "cd": round(acc_cd / n_b, 4),
               "wall": round(acc_wall / n_b, 4), "align": round(acc_al / n_b, 4), "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"  [{arch}] Ep {ep+1:02d}/{epochs} ({rec['sec']:5.1f}s) tot={rec['loss']:.4f} cd={rec['cd']:.4f} wall={rec['wall']:.4f} al={rec['align']:.4f}", flush=True)

    ema.apply_shadow(model)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    sd_save = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save({"model": sd_save, "history": history}, out_ckpt)
    return model, history


def print_row(tag: str, sw: list[dict]) -> None:
    t25 = [x for x in sw if abs(x["thr"] - 0.25) < 1e-6][0]
    bf1 = max(sw, key=lambda x: x["relax4_f1"])
    bf2 = max(sw, key=lambda x: x["relax4_f2"])
    print(
        f"  {tag:26s} | @0.25: Ev10={t25['event_hit_10m']:2d}/{t25['event_tot']}({t25['event_rec_10m']*100:4.1f}%) "
        f"Len10={t25['len_rec_10m']*100:4.1f}% r4F1={t25['relax4_f1']*100:4.1f}% r4F2={t25['relax4_f2']*100:4.1f}% "
        f"CL={t25['cl_comp']*100:4.1f}% flg={t25['flagged_area_pct']:.3f}% "
        f"| bestF1(@{bf1['thr']}):{bf1['relax4_f1']*100:4.1f}% bestF2(@{bf2['thr']}):{bf2['relax4_f2']*100:4.1f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="SGAC-Net KH23 50-year cross-era benchmark (Zero-Shot & Few-Shot)")
    ap.add_argument("--stage", choices=["zs", "ft", "all"], default="all")
    ap.add_argument("--arches", nargs="+", default=["sgac"])
    ap.add_argument("--kh23_root", type=Path, default=Path(os.environ.get("SGAC_KH23_ROOT", "./data/WallUnalignedCD_KH23_v1.0/KH23")))
    ap.add_argument("--wall_data", type=Path, default=Path(os.environ.get("SGAC_WALL_DATA", "./data/WallUnalignedCD_KH23_v1.0/WallUnalignedCD")))
    ap.add_argument("--dinov3_dir", type=str, default=os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m"))
    ap.add_argument("--hfdeps_dir", type=str, default=os.environ.get("SGAC_HFDEPS_DIR", ""))
    ap.add_argument("--stage1_ckpt", type=Path, default=Path(os.environ.get("SGAC_STAGE1_DIR", "./outputs/stage1_wall")) / "best_wall_backbone.pt")
    ap.add_argument("--sgac_ckpt", type=Path, default=Path(os.environ.get("SGAC_OUT_WALL", "./outputs/wall")) / "sgac_single_best.pt")
    ap.add_argument("--ctrl_ckpt", type=Path, default=Path(os.environ.get("SGAC_OUT_WALL", "./outputs/wall")) / "dinov3_siamunet_raw_best.pt")
    ap.add_argument("--out_dir", type=Path, default=Path(os.environ.get("SGAC_OUT_KH23", "./outputs/kh23")))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--epoch_samples", type=int, default=1200)
    ap.add_argument("--infer_bs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true", help="Re-train checkpoints and re-run cached Eval14 predictions.")
    args = ap.parse_args()

    seed_everything(args.seed)

    imagery_root = args.kh23_root / "imagery"
    gt_root = args.kh23_root / "ground_truth"
    mf_path = args.kh23_root / "metadata" / "kh23_master_manifest.json"
    mf_raw = json.loads(mf_path.read_text("utf-8"))
    sites_meta = mf_raw["sites"] if isinstance(mf_raw, dict) and "sites" in mf_raw else mf_raw
    manifest_by_site = {r["site"]: r for r in sites_meta}
    train_sites = [r["site"] for r in sites_meta if r["kh23_transfer_split"] == "train9"]
    eval_sites = [r["site"] for r in sites_meta if r["kh23_transfer_split"] == "eval14"]
    print(f"[KH23] Split verified: KH-Train9={len(train_sites)} | KH-Eval14={len(eval_sites)}", flush=True)

    gt_cache = build_eval_gt_cache(gt_root, eval_sites, manifest_by_site, scale=0.5)
    summary_path = args.out_dir / "kh23_eval14_summary.json"
    summary = json.loads(summary_path.read_text("utf-8")) if summary_path.exists() else {
        "train_sites": train_sites, "eval_sites": eval_sites, "results": {},
    }
    dec_ckpt_map = {"sgac": args.sgac_ckpt, "dinov3_ctrl": args.ctrl_ckpt}

    if args.stage in ("zs", "all"):
        print("\n=== STAGE A: ZERO-SHOT TRANSFER (WallUnalignedCD -> KH-Eval14) ===", flush=True)
        for arch in args.arches:
            mdir = args.out_dir / f"{arch}_zs"
            model = EndToEndKHModel(
                arch=arch, dino_dir=args.dinov3_dir, hf_dir=args.hfdeps_dir,
                stage1_ckpt=args.stage1_ckpt, dec_ckpt=dec_ckpt_map[arch], out_res=128, unfreeze_last_n=0,
            ).cuda()
            infer_eval14(model, imagery_root, eval_sites, "direct", mdir / "direct", batch_size=args.infer_bs, tta=True, overwrite=args.overwrite)
            infer_eval14(model, imagery_root, eval_sites, "pan_harmonized", mdir / "pan", batch_size=args.infer_bs, tta=True, overwrite=args.overwrite)
            del model; gc.collect(); torch.cuda.empty_cache()

            modes = [
                (f"{arch}_ZS_Direct", mdir / "direct", None, "single", "prob_u8"),
                (f"{arch}_ZS_Pan", mdir / "pan", None, "single", "prob_u8"),
                (f"{arch}_ZS_Dual", mdir / "direct", mdir / "pan", "max", "prob_u8"),
            ]
            if arch == "sgac":
                modes.extend([
                    (f"{arch}_ZS_Early_Direct", mdir / "direct", None, "single", "prob_early_u8"),
                    (f"{arch}_ZS_Early_Pan", mdir / "pan", None, "single", "prob_early_u8"),
                    (f"{arch}_ZS_Early_Dual", mdir / "direct", mdir / "pan", "max", "prob_early_u8"),
                ])
            for tag, d1, d2, fus, pk in modes:
                sw = evaluate_prob_maps(gt_cache, eval_sites, d1, d2, fusion=fus, prob_key=pk)
                summary["results"][tag] = sw
                print_row(tag, sw)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.stage in ("ft", "all"):
        print("\n=== STAGE B: FEW-SHOT ADAPTATION (KH-Train9 -> KH-Eval14) ===", flush=True)
        pos_t, nw_t, bg_t = extract_kh23_train_tiles(imagery_root, gt_root, train_sites, scale=0.5, win=512)
        replay_ds = CrossSensorWallReplayDataset(
            args.wall_data, balanced_pos_ratio=0.55,
            epoch_samples=max(600, int(round(args.epoch_samples * 0.45))), seed=args.seed,
        )
        train_ds = KH23HighRecallDataset(pos_t, nw_t, bg_t, replay_ds, epoch_samples=args.epoch_samples, seed=args.seed)

        for arch in args.arches:
            seed_everything(args.seed)
            mdir = args.out_dir / f"{arch}_ft"
            ckpt_out = mdir / "ema_best.pt"
            model = EndToEndKHModel(
                arch=arch, dino_dir=args.dinov3_dir, hf_dir=args.hfdeps_dir,
                stage1_ckpt=args.stage1_ckpt, dec_ckpt=dec_ckpt_map[arch],
                out_res=512, unfreeze_last_n=4, init_flow_gate=(0.0 if arch == "sgac" else None),
            ).cuda()
            if ckpt_out.exists() and not args.overwrite:
                ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"], strict=True)
            else:
                model, hist = train_kh23_model(
                    arch=arch, model=model, train_ds=train_ds, out_ckpt=ckpt_out,
                    epochs=args.epochs, micro_batch=args.micro_batch, eff_batch=args.eff_batch, seed=args.seed,
                )
                (mdir / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

            infer_eval14(model, imagery_root, eval_sites, "direct", mdir / "direct", batch_size=args.infer_bs, tta=True, overwrite=args.overwrite)
            infer_eval14(model, imagery_root, eval_sites, "pan_harmonized", mdir / "pan", batch_size=args.infer_bs, tta=True, overwrite=args.overwrite)
            del model; gc.collect(); torch.cuda.empty_cache()

            modes = [
                (f"{arch}_FT_Direct", mdir / "direct", None, "single", "prob_u8"),
                (f"{arch}_FT_Pan", mdir / "pan", None, "single", "prob_u8"),
                (f"{arch}_FT_Dual", mdir / "direct", mdir / "pan", "max", "prob_u8"),
            ]
            if arch == "sgac":
                modes.extend([
                    (f"{arch}_FT_Early_Direct", mdir / "direct", None, "single", "prob_early_u8"),
                    (f"{arch}_FT_Early_Pan", mdir / "pan", None, "single", "prob_early_u8"),
                    (f"{arch}_FT_Early_Dual", mdir / "direct", mdir / "pan", "max", "prob_early_u8"),
                ])
            for tag, d1, d2, fus, pk in modes:
                sw = evaluate_prob_maps(gt_cache, eval_sites, d1, d2, fusion=fus, prob_key=pk)
                summary["results"][tag] = sw
                print_row(tag, sw)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE] Saved KH23 evaluation summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
