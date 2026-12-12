"""Build WRCD & WRCD-Unaligned (Exact ISPRS'25 ChangeRD 4-Corner Perspective Offset Protocol).

Reads strictly read-only from `$SGAC_WRCD_RAW`
and writes clean dual-mode dataset to `$SGAC_WRCD_UNALIGNED`:
  - `A_raw/`, `A_offset/` (exact ChangeRD ISPRS'25 protocol: 4 corners perturbed by Uniform[-25, +25] px
    on 512x512 = exact scale-equivalent of Uniform[-50, +50] px on 1024x1024!)
  - `B/`, `label/`, `label_A_raw/`, `label_A_offset/`, `label_B/`
  - `flow_ba_gt/<stem>.npz`: exact `flow_ba` (2, 64, 64) [B->A_offset in 512px], `valid_ba` (64, 64),
    and `off_changerd` (8,) in exact ChangeRD corner order [TL, BL, TR, BR]!
  - `list/{train.txt, train_fit.txt, train_val.txt, test.txt}`:
    `train_val` is strictly row-disjoint (`r >= 23`, ZERO spatial overlap with `train_fit`!)
    while `test.txt` is 100% verbatim official WRCD test (980 tiles).
"""
import os
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


SRC_DIR = Path(os.environ.get("SGAC_WRCD_RAW", "./data/WRCD_Raw"))
OUT_DIR = Path(os.environ.get("SGAC_WRCD_UNALIGNED", "./data/WRCD_Unaligned"))
MAX_CORNER_PX = 25  # exact 512x512 equivalent of ChangeRD ISPRS'25 +-50px on 1024x1024


def main():
    t0 = time.time()
    for sub in ("A_raw", "A_offset", "B", "label", "label_A_raw", "label_A_offset", "label_B", "flow_ba_gt", "list"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    tr_names = [x.strip() for x in (SRC_DIR / "list" / "train.txt").read_text("utf-8").splitlines() if x.strip()]
    te_names = [x.strip() for x in (SRC_DIR / "list" / "test.txt").read_text("utf-8").splitlines() if x.strip()]

    # Row-block split of train into train_fit / train_val with 1-row buffer gap (zero tile overlap!)
    rows_set = sorted({int(re.search(r"_r(\d+)_", fn).group(1)) for fn in tr_names})
    val_min_r = rows_set[int(len(rows_set) * 0.82)]
    tr_fit = [fn for fn in tr_names if int(re.search(r"_r(\d+)_", fn).group(1)) < val_min_r - 1]
    tr_val = [fn for fn in tr_names if int(re.search(r"_r(\d+)_", fn).group(1)) >= val_min_r]

    (OUT_DIR / "list" / "train.txt").write_text("\n".join(tr_names) + "\n", encoding="utf-8")
    (OUT_DIR / "list" / "train_fit.txt").write_text("\n".join(tr_fit) + "\n", encoding="utf-8")
    (OUT_DIR / "list" / "train_val.txt").write_text("\n".join(tr_val) + "\n", encoding="utf-8")
    (OUT_DIR / "list" / "test.txt").write_text("\n".join(te_names) + "\n", encoding="utf-8")

    # Deterministic per-file perspective offsets (exact ChangeRD ISPRS'25 protocol)
    rng = np.random.RandomState(20251125)
    all_names = tr_names + te_names
    offsets_map = {fn: rng.randint(-MAX_CORNER_PX, MAX_CORNER_PX + 1, size=(4, 2)).astype(np.float32) for fn in all_names}

    # Exact 64x64 pixel-center grid in 512px coordinates
    c64 = (np.arange(64, dtype=np.float32) + 0.5) * (512.0 / 64.0)
    gy64, gx64 = np.meshgrid(c64, c64, indexing="ij")
    pts_b_64 = np.stack([gx64, gy64, np.ones_like(gx64)], axis=-1).reshape(-1, 3)

    # ChangeRD corner order [TL, BL, TR, BR]
    src_corners = np.array([[0.0, 0.0], [0.0, 512.0], [512.0, 0.0], [512.0, 512.0]], dtype=np.float32)

    def _process(fn: str):
        a = np.asarray(Image.open(SRC_DIR / "A" / fn).convert("RGB"), dtype=np.uint8)
        b = np.asarray(Image.open(SRC_DIR / "B" / fn).convert("RGB"), dtype=np.uint8)
        la = np.asarray(Image.open(SRC_DIR / "label_A" / fn).convert("L"), dtype=np.uint8)
        lb = np.asarray(Image.open(SRC_DIR / "label_B" / fn).convert("L"), dtype=np.uint8)
        lbl = np.asarray(Image.open(SRC_DIR / "label" / fn).convert("L"), dtype=np.uint8)

        # Match ChangeRD gen_offset_data.py:
        # H_src_to_off maps original A (=aligned with B) -> A_offset
        off_pts = src_corners + offsets_map[fn]
        H_b_to_aoff = cv2.getPerspectiveTransform(src_corners, off_pts)  # p_aoff = H(p_b)

        a_off = cv2.warpPerspective(a, H_b_to_aoff, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        la_off = cv2.warpPerspective(la, H_b_to_aoff, (512, 512), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Exact flow_ba(p_b) = p_aoff - p_b in 512px coordinates!
        pa = (pts_b_64 @ H_b_to_aoff.T)
        pa_xy = pa[:, :2] / np.clip(pa[:, 2:3], 1e-5, None)
        fl = (pa_xy - pts_b_64[:, :2]).reshape(64, 64, 2).transpose(2, 0, 1).astype(np.float32)
        valid = ((pa_xy[:, 0] >= 0) & (pa_xy[:, 0] < 512) & (pa_xy[:, 1] >= 0) & (pa_xy[:, 1] < 512)).reshape(64, 64).astype(np.float32)

        # In ChangeRD APT: M maps A_offset -> B = inv(H_b_to_aoff)
        # So for corner c in A_offset, c_in_B = inv(H)(c), off_changerd = c_in_B - c!
        H_inv = np.linalg.inv(H_b_to_aoff)
        c_h = np.hstack([src_corners, np.ones((4, 1), dtype=np.float32)])
        c_in_b = (c_h @ H_inv.T)
        c_in_b = c_in_b[:, :2] / c_in_b[:, 2:3]
        off_changerd = (c_in_b - src_corners).reshape(-1).astype(np.float32)

        Image.fromarray(a).save(OUT_DIR / "A_raw" / fn)
        Image.fromarray(a_off).save(OUT_DIR / "A_offset" / fn)
        Image.fromarray(b).save(OUT_DIR / "B" / fn)
        Image.fromarray(la).save(OUT_DIR / "label_A_raw" / fn)
        Image.fromarray(la_off).save(OUT_DIR / "label_A_offset" / fn)
        Image.fromarray(lb).save(OUT_DIR / "label_B" / fn)
        Image.fromarray(lbl).save(OUT_DIR / "label" / fn)
        np.savez_compressed(
            OUT_DIR / "flow_ba_gt" / f"{Path(fn).stem}.npz",
            flow_ba=fl, valid_ba=valid, off_changerd=off_changerd, H_b_to_aoff=H_b_to_aoff.astype(np.float32),
        )
        return float(np.median(np.hypot(fl[0], fl[1])))

    with ThreadPoolExecutor(max_workers=12) as ex:
        mags = list(ex.map(_process, all_names))

    meta = {
        "protocol": "ChangeRD (ISPRS P&RS 2025) 4-corner perspective warp +-25px on 512x512",
        "n_train": len(tr_names), "n_train_fit": len(tr_fit), "n_train_val": len(tr_val), "n_test": len(te_names),
        "val_min_row": val_min_r,
        "median_shift_px": round(float(np.median(mags)), 2),
        "p90_shift_px": round(float(np.percentile(mags, 90)), 2),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[WRCD-Unaligned] Built {len(all_names)} pairs in {time.time()-t0:.1f}s | {meta}", flush=True)


if __name__ == "__main__":
    main()
