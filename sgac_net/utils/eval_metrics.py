"""Official Metric-Aligned Evaluator for Unaligned Native-B Great Wall Change Detection.

Computes exact 512x512 native-B centerline metrics (matching standard Great Wall CD protocol):
  - P@5m, R@5m, F1@5m  (primary target: BOTH P@5m >= 75% AND F1@5m >= 75%!)
  - P@2m, R@2m, F1@2m  (fine geometric localization)
  - Positive-only subset P/R/F1@5m
  - Stable-window alarm rate (count, %, false-alarm meters)
  - Breakdown by change direction (1=early_disappear, 2=late_appear, 3=both)
  - Breakdown by GT change length (<20m short vs >=20m medium/long)
  - 4-way FP error taxonomy (when `wall_union` is available on dev splits):
      1) stable_window_fp   (cat == 0)
      2) endpoint_overrun   (changed window, 5m < d_gt <= 20m)
      3) unchanged_wall_fp  (changed window, d_gt > 20m & d_wall <= 5m)
      4) off_wall_fp        (changed window, d_gt > 20m & d_wall > 5m)
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def rasterize_polylines_512(polylines, size=512):
    """Rasterize predicted `points_native_B` polylines into a 1px binary mask (512, 512)."""
    if not polylines:
        return np.zeros((size, size), dtype=bool)
    im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(im)
    for pl in polylines:
        pts = pl["points_native_B"] if isinstance(pl, dict) else pl
        if len(pts) == 1:
            x, y = int(round(pts[0][0])), int(round(pts[0][1]))
            if 0 <= x < size and 0 <= y < size:
                im.putpixel((x, y), 1)
        elif len(pts) >= 2:
            draw.line([(float(p[0]), float(p[1])) for p in pts], fill=1, width=1)
    arr = np.asarray(im) > 0
    return skeletonize(arr) if arr.any() else arr


def evaluate_predictions(records, pred_masks_or_polys, data_root: Path, is_sealed: bool = False,
                         subset_ids=None, with_taxonomy: bool = True):
    """Evaluate predictions on `records` (each with id, dx, dy, is_changed, direction).
    `pred_masks_or_polys`: dict[uid -> bool(512,512) skeleton mask OR list of polyline dicts].
    """
    if subset_ids is not None:
        sset = set(subset_ids)
        records = [r for r in records if r["id"] in sset]

    lbl_dir = data_root / ("sealed_test/labels" if is_sealed else "label_B_eval")
    aux_dir = data_root / ("sealed_test/aux" if is_sealed else "train_aux")

    tot = {
        "p5_hit": 0.0, "p5_tot": 0.0, "r5_hit": 0.0, "r5_tot": 0.0,
        "p2_hit": 0.0, "p2_tot": 0.0, "r2_hit": 0.0, "r2_tot": 0.0,
        "pos_p5_hit": 0.0, "pos_p5_tot": 0.0,
        "n_pos": 0, "n_neg": 0, "neg_alarms": 0, "neg_alarm_m": 0.0, "n_cc": 0,
        "fp_stable": 0.0, "fp_endpoint": 0.0, "fp_unchanged_wall": 0.0, "fp_off_wall": 0.0,
    }
    by_dir = {1: [0.0, 0.0, 0.0, 0.0], 2: [0.0, 0.0, 0.0, 0.0], 3: [0.0, 0.0, 0.0, 0.0]}  # ph, pt, rh, rt
    by_len = {"short_<20m": [0.0, 0.0, 0.0, 0.0], "long_>=20m": [0.0, 0.0, 0.0, 0.0]}

    for r in records:
        uid = r["id"]
        dx, dy = float(r["dx"]), float(r["dy"])
        px_m = 0.5 * (dx + dy)

        ev = np.asarray(Image.open(lbl_dir / f"{uid}.png"))
        valid = (ev != 255)
        gt = (ev == 1)

        pred_in = pred_masks_or_polys.get(uid, None)
        if pred_in is None:
            pred = np.zeros((512, 512), dtype=bool)
        elif isinstance(pred_in, np.ndarray):
            pred = pred_in.astype(bool)
            if pred.shape != (512, 512):
                pred = cv2.resize(pred.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                if pred.any():
                    pred = skeletonize(pred)
        else:
            pred = rasterize_polylines_512(pred_in, 512)

        # Evaluate strictly inside valid common FOV (matching official protocol)
        pred_v = pred & valid
        tot["n_cc"] += count_skeleton_components(pred_v)
        p_m = float(pred_v.sum()) * px_m
        g_m = float(gt.sum()) * px_m

        if r["is_changed"]:
            tot["n_pos"] += 1
        else:
            tot["n_neg"] += 1
            if p_m > 0:
                tot["neg_alarms"] += 1
                tot["neg_alarm_m"] += p_m

        tot["p5_tot"] += p_m
        tot["p2_tot"] += p_m
        tot["r5_tot"] += g_m
        tot["r2_tot"] += g_m
        if r["is_changed"]:
            tot["pos_p5_tot"] += p_m

        d_gt = distance_transform_edt(~gt, sampling=(dy, dx)) if gt.any() else None
        d_pr = distance_transform_edt(~pred_v, sampling=(dy, dx)) if pred_v.any() else None

        p5_h = float((d_gt[pred_v] <= 5.0).sum()) * px_m if (pred_v.any() and d_gt is not None) else 0.0
        p2_h = float((d_gt[pred_v] <= 2.0).sum()) * px_m if (pred_v.any() and d_gt is not None) else 0.0
        r5_h = float((d_pr[gt] <= 5.0).sum()) * px_m if (gt.any() and d_pr is not None) else 0.0
        r2_h = float((d_pr[gt] <= 2.0).sum()) * px_m if (gt.any() and d_pr is not None) else 0.0

        tot["p5_hit"] += p5_h
        tot["p2_hit"] += p2_h
        tot["r5_hit"] += r5_h
        tot["r2_hit"] += r2_h
        if r["is_changed"]:
            tot["pos_p5_hit"] += p5_h
            d = int(r["direction"])
            if d in by_dir:
                by_dir[d][0] += p5_h; by_dir[d][1] += p_m; by_dir[d][2] += r5_h; by_dir[d][3] += g_m
            lk = "short_<20m" if g_m < 20.0 else "long_>=20m"
            by_len[lk][0] += p5_h; by_len[lk][1] += p_m; by_len[lk][2] += r5_h; by_len[lk][3] += g_m

        # 4-way FP error taxonomy
        if with_taxonomy and pred_v.any():
            if not r["is_changed"]:
                tot["fp_stable"] += p_m
            else:
                fp_mask = pred_v & (d_gt > 5.0)
                if fp_mask.any():
                    ep_m = fp_mask & (d_gt <= 20.0)
                    far_m = fp_mask & (d_gt > 20.0)
                    tot["fp_endpoint"] += float(ep_m.sum()) * px_m
                    if far_m.any():
                        with np.load(aux_dir / f"{uid}.npz") as z:
                            wu = (z["wall_B_nativeB"] == 1) | (z["wall_A_in_B"] == 1)
                        if wu.any():
                            d_w = distance_transform_edt(~wu, sampling=(dy, dx))
                            on_w = far_m & (d_w <= 5.0)
                            tot["fp_unchanged_wall"] += float(on_w.sum()) * px_m
                            tot["fp_off_wall"] += float((far_m & ~on_w).sum()) * px_m
                        else:
                            tot["fp_off_wall"] += float(far_m.sum()) * px_m

    def _prf(ph, pt, rh, rt):
        p = ph / max(pt, 1e-8)
        r = rh / max(rt, 1e-8)
        f = 2 * p * r / max(p + r, 1e-8)
        q = compute_directional_cl_quality(ph, pt, rh, rt)
        return {"P": round(p * 100, 2), "R": round(r * 100, 2), "F1": round(f * 100, 2), "Q": q}

    fp_tot = max(tot["fp_stable"] + tot["fp_endpoint"] + tot["fp_unchanged_wall"] + tot["fp_off_wall"], 1e-8)
    res = {
        "n_total": tot["n_pos"] + tot["n_neg"], "n_pos": tot["n_pos"], "n_neg": tot["n_neg"],
        "n_cc": tot["n_cc"],
        "at5m": _prf(tot["p5_hit"], tot["p5_tot"], tot["r5_hit"], tot["r5_tot"]),
        "at2m": _prf(tot["p2_hit"], tot["p2_tot"], tot["r2_hit"], tot["r2_tot"]),
        "pos_only_5m": _prf(tot["pos_p5_hit"], tot["pos_p5_tot"], tot["r5_hit"], tot["r5_tot"]),
        "stable_alarms": {
            "count": tot["neg_alarms"],
            "rate_pct": round(tot["neg_alarms"] / max(tot["n_neg"], 1) * 100, 2),
            "alarm_meters": round(tot["neg_alarm_m"], 1),
        },
        "by_direction_5m": {str(k): _prf(*v) for k, v in by_dir.items()},
        "by_length_5m": {k: _prf(*v) for k, v in by_len.items()},
    }
    if with_taxonomy:
        res["fp_taxonomy_pct"] = {
            "stable_window": round(tot["fp_stable"] / fp_tot * 100, 1),
            "endpoint_overrun_5_20m": round(tot["fp_endpoint"] / fp_tot * 100, 1),
            "unchanged_wall_gt20m": round(tot["fp_unchanged_wall"] / fp_tot * 100, 1),
            "off_wall_gt20m": round(tot["fp_off_wall"] / fp_tot * 100, 1),
            "total_fp_meters": round(fp_tot if fp_tot > 1e-6 else 0.0, 1),
        }
    return res


def compute_pixel_cd_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, valid_mask: np.ndarray = None) -> dict:
    """Compute standard 2D foreground precision, recall, F1, and change-class IoU_1 (%)."""
    pr = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    if valid_mask is not None:
        v = valid_mask.astype(bool)
        pr = pr & v
        gt = gt & v
    tp = float((pr & gt).sum())
    fp = float((pr & (~gt)).sum())
    fn = float(((~pr) & gt).sum())
    p = tp / max(tp + fp, 1e-8)
    r = tp / max(tp + fn, 1e-8)
    f1 = 2.0 * p * r / max(p + r, 1e-8)
    iou1 = tp / max(tp + fp + fn, 1e-8)
    return {
        "P": round(100.0 * p, 2),
        "R": round(100.0 * r, 2),
        "F1": round(100.0 * f1, 2),
        "IoU1": round(100.0 * iou1, 2),
    }


def compute_relaxed_f_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, radius_px: int = 4) -> dict:
    """Compute boundary-relaxed Precision, Recall, Relax-F1, and Relax-F2 (Mnih, 2013).

    Used on 50-year cross-era KH-Eval14 corridors with residual film distortion (radius_px=4, ~2.1 m).
    """
    pr = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    k = 2 * int(radius_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gt_buf = cv2.dilate(gt.astype(np.uint8), kernel) > 0
    pr_buf = cv2.dilate(pr.astype(np.uint8), kernel) > 0
    rp = float((pr & gt_buf).sum()) / max(float(pr.sum()), 1e-8) if pr.any() else 0.0
    rr = float((gt & pr_buf).sum()) / max(float(gt.sum()), 1e-8) if gt.any() else 0.0
    f1 = 2.0 * rp * rr / max(rp + rr, 1e-8)
    f2 = 5.0 * rp * rr / max(4.0 * rp + rr, 1e-8)
    return {
        "Relax_Prec": round(100.0 * rp, 2),
        "Relax_Rec": round(100.0 * rr, 2),
        "Relax_F1": round(100.0 * f1, 2),
        "Relax_F2": round(100.0 * f2, 2),
    }


def compute_directional_cl_quality(p_hit: float, p_tot: float, r_hit: float, r_tot: float) -> float:
    """Compute directional buffered-line quality CL_Q@delta (%).

    CL_Q = |S(Y_hat) cap B_delta(S(Y))| / (|S(Y_hat)| + |S(Y)| - |S(Y) cap B_delta(S(Y_hat))|)
    """
    denom = max(p_tot + r_tot - r_hit, 1e-8)
    return round(100.0 * p_hit / denom, 2)


def count_skeleton_components(skel_mask: np.ndarray) -> int:
    """Count 8-connected skeleton components (N_cc) for topological fragmentation analysis."""
    if not skel_mask.any():
        return 0
    num_labels, _ = cv2.connectedComponents(skel_mask.astype(np.uint8), connectivity=8)
    return int(num_labels - 1)
