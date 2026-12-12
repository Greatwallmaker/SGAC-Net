"""Precompute 128x128 direction-aware training targets for WallUnalignedCD (`targets_128_dev.npz`).

Generates:
  - `ids`: pair IDs from `samples_dev.jsonl` (train + val)
  - `t_early`: soft Gaussian distance target for disappearance (dir=1/3, sigma=2.2 m)
  - `t_late`:  soft Gaussian distance target for restoration/emergence (dir=2/3, sigma=1.6 m)
  - `t_any`:   unified directional change target
  - `t_ep`:    1D centerline endpoint target (sigma=2.5 m)
  - `unchanged_wall`: intact Great Wall hard-negative weighting mask (>5 m from changes)
  - `valid_lbl`: valid label mask on the 128x128 grid

Usage:
  python tools/build_train_targets.py --data_root ./data/WallUnalignedCD --out_cache ./outputs/targets_128_dev.npz
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


DATA_ROOT = Path(os.environ.get("SGAC_WALL_DATA", "./data/WallUnalignedCD"))
OUT_CACHE = Path(os.environ.get("SGAC_TARGET_CACHE", "./outputs/targets_128_dev.npz"))


def _pool4_any(m512: np.ndarray) -> np.ndarray:
    return m512.reshape(128, 4, 128, 4).any(axis=(1, 3))


def build_128_targets(data_root: Path, dev_rows: list, cache_path: Path, force: bool = False) -> dict:
    """Precompute exact 128x128 direction-aware targets, endpoint masks, and unchanged-wall hard-neg masks."""
    if cache_path.exists() and not force:
        print(f"Loading cached 128x128 targets from {cache_path}", flush=True)
        return dict(np.load(cache_path))

    n_rows = len(dev_rows)
    t_early = np.zeros((n_rows, 128, 128), dtype=np.float16)
    t_late = np.zeros((n_rows, 128, 128), dtype=np.float16)
    t_any = np.zeros((n_rows, 128, 128), dtype=np.float16)
    t_ep = np.zeros((n_rows, 128, 128), dtype=np.float16)
    unchanged_wall = np.zeros((n_rows, 128, 128), dtype=np.uint8)
    valid_lbl = np.zeros((n_rows, 128, 128), dtype=np.uint8)

    t0 = time.time()
    kernel8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for i, r in enumerate(dev_rows):
        u = r["id"]
        dx4, dy4 = float(r["dx"]) * 4.0, float(r["dy"]) * 4.0
        cl = np.asarray(Image.open(data_root / "centerline_B" / f"{u}.png"))
        val512 = (cl != 255)
        valid_lbl[i] = (val512.reshape(128, 4, 128, 4).mean(axis=(1, 3)) > 0.5).astype(np.uint8)

        # Unchanged wall mask from train_aux (used strictly for hard-negative loss weighting)
        with np.load(data_root / "train_aux" / f"{u}.npz") as z:
            wu = (z["wall_B_nativeB"] == 1) | (z["wall_A_in_B"] == 1)
        wu128 = _pool4_any(wu)

        if r["is_changed"]:
            e128 = _pool4_any((cl == 1) | (cl == 3))
            l128 = _pool4_any((cl == 2) | (cl == 3))
            a128 = _pool4_any((cl > 0) & (cl < 255))

            if e128.any():
                de = distance_transform_edt(~e128, sampling=(dy4, dx4))
                t_early[i] = np.exp(-0.5 * (de / 2.2) ** 2).astype(np.float16)
            if l128.any():
                dl = distance_transform_edt(~l128, sampling=(dy4, dx4))
                t_late[i] = np.exp(-0.5 * (dl / 1.6) ** 2).astype(np.float16)
            if a128.any():
                da = distance_transform_edt(~a128, sampling=(dy4, dx4))
                sig = 1.6 if int(r["direction"]) == 2 else 2.2
                t_any[i] = np.exp(-0.5 * (da / sig) ** 2).astype(np.float16)
                sk = skeletonize(a128)
                nb = cv2.filter2D(sk.astype(np.uint8), -1, kernel8)
                eps = sk & (nb <= 1)
                if eps.any():
                    dep = distance_transform_edt(~eps, sampling=(dy4, dx4))
                    t_ep[i] = np.exp(-0.5 * (dep / 2.5) ** 2).astype(np.float16)
                unchanged_wall[i] = (wu128 & (da > 5.0)).astype(np.uint8)
        else:
            unchanged_wall[i] = wu128.astype(np.uint8)

    data = {
        "ids": np.array([r["id"] for r in dev_rows]),
        "t_early": t_early,
        "t_late": t_late,
        "t_any": t_any,
        "t_ep": t_ep,
        "unchanged_wall": unchanged_wall,
        "valid_lbl": valid_lbl,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data)
    print(f"Built & cached {n_rows} 128x128 targets in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return data


def main():
    ap = argparse.ArgumentParser(description="Build 128x128 directional training target cache for WallUnalignedCD.")
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT, help="Path to WallUnalignedCD root directory.")
    ap.add_argument("--out_cache", type=Path, default=OUT_CACHE, help="Output path for targets_128_dev.npz.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing cache file if present.")
    args = ap.parse_args()

    dev_path = args.data_root / "samples_dev.jsonl"
    dev_rows = [json.loads(l) for l in dev_path.read_text("utf-8").splitlines() if l.strip()]
    build_128_targets(args.data_root, dev_rows, args.out_cache, force=args.force)


if __name__ == "__main__":
    main()
