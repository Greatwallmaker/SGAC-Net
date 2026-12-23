"""Offline 3-Tier RoMa v2 Registration Exporter for WallUnalignedCD (Stage-2 Baseline Pre-Alignment).

Generates per-pair backward displacement fields (`<uid>.npz` containing `flow_ba`, `flow_ab`,
`valid_ba`, `conf_ba`, `cycle_m`, `aligned`, `method`, `n_inliers`) consumed by
`tools/train_dinov3_control.py --mode romav2`.

3-Tier Automatic Alignment Cascade:
  Tier 1: North-Up Satellite Jacobian-constrained RoMa v2 (`fast`) on raw RGB -> RANSAC affine + TPS
  Tier 2: CLAHE luminance-structure RoMa v2 fallback for severe cross-season hue/shadow shifts
  Tier 3: Optional Stage-1 single-date wall-ridge geometric fallback (enabled when `--pack_dir` exists)

Prerequisites:
  Install official RoMa v2 (`https://github.com/Parskatt/romav2`) or point `--roma_root`
  (or env `SGAC_ROMA_ROOT`) to a local offline bundle containing `vendor/RoMaV2/src`,
  `vendor/dinov3`, and `weights/romav2.0.1.pt`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator


DATA_ROOT = Path(os.environ.get("SGAC_WALL_DATA", "./data/WallUnalignedCD"))
PACK_DIR = Path(os.environ.get("SGAC_VIEW_PACK", "./outputs/stage1_wall/view_pack"))
ROMA_ROOT = os.environ.get("SGAC_ROMA_ROOT", "")
ALIGN_DIR = Path(os.environ.get("SGAC_ALIGN_DIR", "./outputs/stage2_align"))


def _chunked_local_corr(
    feature0, feature1, warp, local_window, B, K, c, r, h, w, device,
    padding_mode="zeros", sample_mode="bilinear", dtype=None,
):
    import torch
    import torch.nn.functional as F

    result = torch.empty((B, K, h, w), device=device, dtype=dtype or feature0.dtype)
    for b in range(B):
        for y in range(0, h, 8):
            y1 = min(h, y + 8)
            nh = y1 - y
            coordinates = (warp[b, y:y1, :, None] + local_window[:, None, None]).reshape(1, nh, w * K, 2)
            with torch.no_grad():
                f = F.grid_sample(
                    feature1[b:b + 1], coordinates,
                    padding_mode=padding_mode, align_corners=False, mode=sample_mode,
                ).reshape(c, nh, w, K)
            result[b, :, y:y1] = (feature0[b, :, y:y1, :, None] / (c ** 0.5) * f).sum(0).permute(2, 0, 1)
    return result


def _clahe_structure_rgb(img_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return np.repeat(l_eq[:, :, None], 3, axis=2)


def _wall_ridge_fallback(img_a, img_b, va_img, vb_img, wall_a_256, wall_b_256, max_shift_px: float = 125.0):
    """Tier 3: Align extreme cross-season pairs via Stage-1 single-date wall-ridge + CLAHE edge maps."""
    if wall_a_256 is None or wall_b_256 is None:
        return None
    wa = np.clip(wall_a_256.astype(np.float32), 0.0, 1.0)
    wb = np.clip(wall_b_256.astype(np.float32), 0.0, 1.0)
    if wa.max() < 0.25 or wb.max() < 0.25:
        return None

    def _edge256(rgb):
        g = _clahe_structure_rgb(rgb)[:, :, 0].astype(np.float32) / 255.0
        g2 = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        return np.clip(mag / max(float(np.percentile(mag, 98)), 1e-4), 0.0, 1.0)

    va256 = cv2.resize(va_img.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
    vb256 = cv2.resize(vb_img.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
    sig_a = (0.75 * cv2.GaussianBlur(wa, (5, 5), 1.0) + 0.25 * _edge256(img_a)) * va256
    sig_b = (0.75 * cv2.GaussianBlur(wb, (5, 5), 1.0) + 0.25 * _edge256(img_b)) * vb256

    margin = 48
    tpl = sig_b[margin:256 - margin, margin:256 - margin]
    if float(tpl.std()) < 1e-3 or float(sig_a.std()) < 1e-3:
        return None
    res = cv2.matchTemplate(sig_a, tpl, cv2.TM_CCOEFF_NORMED)
    by, bx = np.unravel_index(np.argmax(res), res.shape)
    peak = float(res[by, bx])
    if peak < 0.32:
        return None

    sidelobe = res.copy()
    sidelobe[max(0, by - 4):min(res.shape[0], by + 5), max(0, bx - 4):min(res.shape[1], bx + 5)] = np.nan
    s_mu = float(np.nanmean(sidelobe))
    s_sd = max(float(np.nanstd(sidelobe)), 1e-4)
    if (peak - s_mu) / s_sd < 4.0:
        return None

    dx_sub = dy_sub = 0.0
    if 0 < bx < res.shape[1] - 1:
        l, c0, r = res[by, bx - 1], res[by, bx], res[by, bx + 1]
        if (l - 2 * c0 + r) < -1e-6:
            dx_sub = float(np.clip(0.5 * (l - r) / (l - 2 * c0 + r), -0.5, 0.5))
    if 0 < by < res.shape[0] - 1:
        u, c0, d = res[by - 1, bx], res[by, bx], res[by + 1, bx]
        if (u - 2 * c0 + d) < -1e-6:
            dy_sub = float(np.clip(0.5 * (u - d) / (u - 2 * c0 + d), -0.5, 0.5))

    tx_256 = (bx + dx_sub) - margin
    ty_256 = (by + dy_sub) - margin
    if np.hypot(tx_256 * 2.0, ty_256 * 2.0) > max_shift_px:
        return None

    M = np.array([[1.0, 0.0, tx_256], [0.0, 1.0, ty_256]], dtype=np.float32)
    try:
        M_try = M.copy()
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        cc, M_try = cv2.findTransformECC(sig_b, sig_a, M_try, cv2.MOTION_EUCLIDEAN, crit)
        angle_deg = abs(np.degrees(np.arctan2(M_try[1, 0], M_try[0, 0])))
        delta_t = np.hypot(M_try[0, 2] - tx_256, M_try[1, 2] - ty_256)
        if cc > peak + 0.01 and angle_deg <= 3.5 and delta_t <= 6.0:
            M = M_try
            peak = float(cc)
    except Exception:
        pass

    yy, xx = np.mgrid[:64, :64].astype(np.float32)
    pts512 = np.stack([xx * 8.0 + 3.5, yy * 8.0 + 3.5], axis=-1)
    dst256 = (pts512 * 0.5).reshape(-1, 2) @ M[:, :2].T + M[:, 2]
    dst512 = (dst256 * 2.0).reshape(64, 64, 2).astype(np.float32)
    flow_ba = (dst512 - pts512).transpose(2, 0, 1).astype(np.float32)

    f_idx = (dst512 - 3.5) / 8.0
    in_b = (dst512[..., 0] >= 0) & (dst512[..., 0] <= 511) & (dst512[..., 1] >= 0) & (dst512[..., 1] <= 511)
    src_ok = cv2.remap(
        va_img.astype(np.float32), f_idx[..., 0], f_idx[..., 1],
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    ) > 0.95
    valid_ba = vb_img & in_b & src_ok
    if valid_ba.mean() < 0.30:
        return None

    return {
        "flow_ba": flow_ba,
        "flow_ab": -flow_ba,
        "valid_ba": valid_ba,
        "conf_ba": np.full((64, 64), float(np.clip(peak, 0.2, 0.75)), dtype=np.float32),
        "cycle_m": np.full((64, 64), 2.5, dtype=np.float32),
        "aligned": True,
        "method": "wall_ridge",
        "n_inliers": int(round(peak * 100)),
    }


class DualRGBAlignerV3:
    def __init__(self, roma_root: str = "", setting: str = "fast", device: str = "cuda:0", max_shift_px: float = 125.0):
        import torch

        if str(device).startswith("cuda:"):
            torch.cuda.set_device(int(str(device).split(":")[1]))
        self.torch = torch
        self.device = device
        self.max_shift_px = float(max_shift_px)

        root = Path(roma_root) if roma_root else None
        local_src = (root / "vendor" / "RoMaV2" / "src") if root is not None else None
        if local_src is not None and local_src.is_dir():
            sys.path.insert(0, str(local_src))
            lc = importlib.import_module("romav2.local_correlation")
            lc.native_torch_local_corr = _chunked_local_corr

            old_load = torch.hub.load
            old_state = torch.hub.load_state_dict_from_url

            def _arch(repo_or_dir, model, **kw):
                kw.pop("skip_validation", None)
                return old_load(str(root / "vendor" / "dinov3"), model, source="local", **kw)

            def _weights(url, **kw):
                return torch.load(root / "weights" / "romav2.0.1.pt", map_location="cpu", weights_only=True)

            torch.hub.load = _arch
            torch.hub.load_state_dict_from_url = _weights
            try:
                from romav2 import RoMaV2
                self.net = RoMaV2(RoMaV2.Cfg(setting=setting)).to(device)
                self.net.bidirectional = True
            finally:
                torch.hub.load = old_load
                torch.hub.load_state_dict_from_url = old_state
        else:
            try:
                lc = importlib.import_module("romav2.local_correlation")
                lc.native_torch_local_corr = _chunked_local_corr
                from romav2 import RoMaV2
            except ImportError as exc:
                raise ImportError(
                    "RoMa v2 is not installed. Install `romav2` from https://github.com/Parskatt/romav2 "
                    "or pass `--roma_root /path/to/roma_bundle`."
                ) from exc
            self.net = RoMaV2(RoMaV2.Cfg(setting=setting)).to(device)
            self.net.bidirectional = True

        yy, xx = np.mgrid[:64, :64].astype(np.float32)
        self.pts64 = np.stack([xx * 8.0 + 3.5, yy * 8.0 + 3.5], axis=-1)

    def _run_roma(self, img_a, img_b):
        with self.torch.inference_mode():
            pred = self.net.match(np.ascontiguousarray(img_a.copy()), np.ascontiguousarray(img_b.copy()))
        w_ba = pred["warp_BA"][0].float().cpu().numpy()
        w_ab = pred["warp_AB"][0].float().cpu().numpy()
        ov_ba = pred["overlap_BA"][0, ..., 0].float().cpu().numpy()
        ov_ab = pred["overlap_AB"][0, ..., 0].float().cpu().numpy()
        del pred
        map_ba = ((cv2.resize(w_ba, (64, 64), interpolation=cv2.INTER_LINEAR) + 1.0) * 256.0 - 0.5).astype(np.float32)
        map_ab = ((cv2.resize(w_ab, (64, 64), interpolation=cv2.INTER_LINEAR) + 1.0) * 256.0 - 0.5).astype(np.float32)
        c_ba = cv2.resize(ov_ba, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        c_ab = cv2.resize(ov_ab, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return map_ba, map_ab, c_ba, c_ab

    def _extract_northup_anchors(self, map_fwd, map_rev, ov_fwd, ov_rev, valid_src_img, valid_tgt_img, sp):
        pts = self.pts64
        q_idx = (map_fwd - 3.5) / 8.0
        rev_back = cv2.remap(map_rev, q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        ov_back = cv2.remap(ov_rev, q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        fb_m = np.linalg.norm((rev_back - pts) * sp, axis=-1)
        conf = np.minimum(ov_fwd, ov_back)

        dy, dx = np.gradient(map_fwd, axis=(0, 1))
        j00, j10 = dx[..., 0] / 8.0, dx[..., 1] / 8.0
        j01, j11 = dy[..., 0] / 8.0, dy[..., 1] / 8.0
        det = j00 * j11 - j01 * j10
        north_up = (j00 > 0.35) & (j11 > 0.35) & (np.abs(j01) < 0.65) & (np.abs(j10) < 0.65) & (det > 0.25) & (det < 3.5)

        shift_px = np.linalg.norm(map_fwd - pts, axis=-1)
        inside_src = (map_fwd[..., 0] >= 2) & (map_fwd[..., 0] <= 509) & (map_fwd[..., 1] >= 2) & (map_fwd[..., 1] <= 509)
        src_seen = cv2.remap(
            valid_src_img.astype(np.float32), q_idx[..., 0], q_idx[..., 1],
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        ) > 0.95
        base_ok = valid_tgt_img & inside_src & src_seen & north_up & (shift_px <= self.max_shift_px)
        return base_ok, conf, fb_m

    def _fit_from_anchors(self, map_fwd, base_ok, conf, fb_m, valid_src_img, valid_tgt_img):
        pts = self.pts64
        for c_thr, fb_thr in [(0.40, 2.5), (0.25, 3.5), (0.12, 5.0), (0.05, 6.5)]:
            anc_mask = base_ok & (conf >= c_thr) & (fb_m <= fb_thr)
            if anc_mask.sum() >= 35:
                break
        if int(anc_mask.sum()) < 10:
            return None, None, 0

        src_pts = pts[anc_mask].reshape(-1, 2)
        dst_pts = map_fwd[anc_mask].reshape(-1, 2)
        anc_conf = conf[anc_mask].reshape(-1)
        deltas = dst_pts - src_pts
        sub = deltas[::max(1, len(deltas) // 200)]
        dmat = np.linalg.norm(deltas[:, None, :] - sub[None, :, :], axis=-1)
        best_t = sub[int(np.argmax((np.maximum(0.0, 1.0 - dmat / 24.0) * anc_conf[:, None]).sum(axis=0)))]
        t_inl = np.linalg.norm(deltas - best_t, axis=-1) <= 24.0
        if t_inl.sum() < 10:
            return None, None, int(t_inl.sum())

        t_ref = np.average(deltas[t_inl], axis=0, weights=anc_conf[t_inl])
        if np.linalg.norm(t_ref) > self.max_shift_px:
            return None, None, 0

        M = np.array([[1.0, 0.0, t_ref[0]], [0.0, 1.0, t_ref[1]]], dtype=np.float32)
        inlier_flags = t_inl
        if t_inl.sum() >= 25:
            M_aff, mask_aff = cv2.estimateAffine2D(
                src_pts[t_inl], dst_pts[t_inl], method=cv2.RANSAC,
                ransacReprojThreshold=16.0, maxIters=2000, confidence=0.995,
            )
            if M_aff is not None and mask_aff is not None and mask_aff.sum() >= 20:
                lin_err = float(np.linalg.norm(M_aff[:, :2] - np.eye(2), ord="fro"))
                det_M = float(M_aff[0, 0] * M_aff[1, 1] - M_aff[0, 1] * M_aff[1, 0])
                if lin_err <= 0.22 and 0.80 <= det_M <= 1.25:
                    M = M_aff.astype(np.float32)
                    pred_all = src_pts @ M[:, :2].T + M[:, 2]
                    inlier_flags = np.linalg.norm(dst_pts - pred_all, axis=-1) <= 20.0

        n_inl = int(inlier_flags.sum())
        if n_inl < 10:
            return None, None, n_inl

        flat_pts = pts.reshape(-1, 2)
        aff_map = (flat_pts @ M[:, :2].T + M[:, 2]).reshape(64, 64, 2).astype(np.float32)
        inl_src, inl_dst, inl_conf = src_pts[inlier_flags], dst_pts[inlier_flags], anc_conf[inlier_flags]
        inl_res = inl_dst - (inl_src @ M[:, :2].T + M[:, 2])

        if len(inl_src) > 320:
            cid = np.clip((inl_src[:, 1] / 512.0 * 18).astype(int), 0, 17) * 18 + np.clip((inl_src[:, 0] / 512.0 * 18).astype(int), 0, 17)
            seen, keep = set(), []
            for idx in np.argsort(-inl_conf):
                c_i = int(cid[idx])
                if c_i not in seen:
                    seen.add(c_i)
                    keep.append(idx)
            inl_src, inl_res = inl_src[keep], inl_res[keep]

        quads = len({(int(y >= 256), int(x >= 256)) for x, y in inl_src})
        span = np.ptp(inl_src, axis=0) / 511.0 if len(inl_src) else np.zeros(2)
        if len(inl_src) >= 24 and quads >= 2 and float(span.min()) >= 0.20:
            try:
                rbf = RBFInterpolator(
                    inl_src / 512.0, inl_res, kernel="thin_plate_spline",
                    smoothing=max(1.0, len(inl_src) * 0.025), degree=1,
                )
                res_grid = rbf(flat_pts / 512.0).reshape(64, 64, 2).astype(np.float32)
                max_res = min(28.0, max(10.0, float(np.percentile(np.linalg.norm(inl_res, axis=-1), 95)) * 1.4))
                rmag = np.linalg.norm(res_grid, axis=-1, keepdims=True)
                res_grid = np.where(rmag > max_res, res_grid * (max_res / np.maximum(rmag, 1e-6)), res_grid)
                smooth_map = aff_map + res_grid
            except Exception:
                smooth_map = aff_map
        else:
            smooth_map = aff_map

        agree_px = np.linalg.norm(map_fwd - smooth_map, axis=-1)
        direct_ok = base_ok & (conf >= 0.35) & (fb_m <= 2.5) & (agree_px <= 7.0)
        alpha = np.where(direct_ok, np.clip((conf - 0.30) / 0.45, 0.0, 0.85), 0.0).astype(np.float32)
        final_map = alpha[..., None] * map_fwd + (1.0 - alpha[..., None]) * smooth_map
        flow = (final_map - pts).transpose(2, 0, 1).astype(np.float32)

        f_idx = (final_map - 3.5) / 8.0
        in_b = (final_map[..., 0] >= 0) & (final_map[..., 0] <= 511) & (final_map[..., 1] >= 0) & (final_map[..., 1] <= 511)
        src_ok = cv2.remap(
            valid_src_img.astype(np.float32), f_idx[..., 0], f_idx[..., 1],
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        ) > 0.95
        valid = valid_tgt_img & in_b & src_ok
        if valid.mean() < 0.30:
            return None, None, 0
        return flow, valid, n_inl

    def align(self, img_a, img_b, valid_a_512=None, valid_b_512=None, sp=(0.25, 0.30),
              wall_a_256=None, wall_b_256=None):
        sp = np.asarray(sp, dtype=np.float32)
        va512 = (valid_a_512 > 0) if valid_a_512 is not None else (img_a.max(axis=2) > 0)
        vb512 = (valid_b_512 > 0) if valid_b_512 is not None else (img_b.max(axis=2) > 0)
        va_img = cv2.resize(va512.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.90
        vb_img = cv2.resize(vb512.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.90

        map_ba, map_ab, c_ba, c_ab = self._run_roma(img_a, img_b)
        ok_ba, conf_ba, fb_ba = self._extract_northup_anchors(map_ba, map_ab, c_ba, c_ab, va_img, vb_img, sp)
        flow_ba, valid_ba, n_inl = self._fit_from_anchors(map_ba, ok_ba, conf_ba, fb_ba, va_img, vb_img)
        method = "roma_rgb"

        if flow_ba is None or n_inl < 60:
            ga, gb = _clahe_structure_rgb(img_a), _clahe_structure_rgb(img_b)
            m_ba2, m_ab2, c_ba2, c_ab2 = self._run_roma(ga, gb)
            ok_ba2, conf_ba2, fb_ba2 = self._extract_northup_anchors(m_ba2, m_ab2, c_ba2, c_ab2, va_img, vb_img, sp)
            fl2, val2, n2 = self._fit_from_anchors(m_ba2, ok_ba2, conf_ba2, fb_ba2, va_img, vb_img)
            if fl2 is not None and (flow_ba is None or n2 > n_inl * 1.25):
                flow_ba, valid_ba, n_inl = fl2, val2, n2
                map_ba, map_ab, c_ba, c_ab, conf_ba = m_ba2, m_ab2, c_ba2, c_ab2, conf_ba2
                method = "roma_clahe"

        if flow_ba is None or n_inl < 20:
            wr = _wall_ridge_fallback(img_a, img_b, va_img, vb_img, wall_a_256, wall_b_256, self.max_shift_px)
            if wr is not None and (flow_ba is None or n_inl < 15):
                return wr

        if flow_ba is None:
            zero = np.zeros((2, 64, 64), dtype=np.float32)
            return {
                "flow_ba": zero, "flow_ab": zero, "valid_ba": va_img & vb_img,
                "conf_ba": np.zeros((64, 64), dtype=np.float32),
                "cycle_m": np.full((64, 64), 10.0, dtype=np.float32),
                "aligned": False, "method": "identity", "n_inliers": 0,
            }

        ok_ab, conf_ab, fb_ab = self._extract_northup_anchors(map_ab, map_ba, c_ab, c_ba, vb_img, va_img, sp)
        flow_ab, _, _ = self._fit_from_anchors(map_ab, ok_ab, conf_ab, fb_ab, vb_img, va_img)
        if flow_ab is not None:
            pts = self.pts64
            q_idx = (pts + flow_ba.transpose(1, 2, 0) - 3.5) / 8.0
            rev_ab = np.stack([
                cv2.remap(flow_ab[0], q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
                cv2.remap(flow_ab[1], q_idx[..., 0], q_idx[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
            ], axis=-1)
            cycle_m = np.linalg.norm((flow_ba.transpose(1, 2, 0) + rev_ab) * sp, axis=-1).astype(np.float32)
        else:
            flow_ab = -flow_ba
            cycle_m = np.full((64, 64), 3.0, dtype=np.float32)

        return {
            "flow_ba": flow_ba, "flow_ab": flow_ab, "valid_ba": valid_ba,
            "conf_ba": conf_ba.astype(np.float32), "cycle_m": cycle_m,
            "aligned": True, "method": method, "n_inliers": int(n_inl),
        }


def _load_rows(data_root: Path, split: str) -> list[dict]:
    rows = []
    if split in ("train", "val", "dev", "all"):
        dev_rows = [json.loads(l) for l in (data_root / "samples_dev.jsonl").read_text("utf-8").splitlines() if l.strip()]
        if split in ("train", "val"):
            dev_rows = [r for r in dev_rows if r["split"] == split]
        rows.extend(dev_rows)
    if split in ("test", "all"):
        req_p = data_root / "sealed_test" / "requests.json"
        if req_p.is_file():
            for q in json.loads(req_p.read_text("utf-8")):
                rows.append({"id": q["id"], "split": "test", "dx": q["dx"], "dy": q["dy"], "is_changed": False})
        else:
            mf_p = data_root / "sealed_test" / "sealed_manifest.jsonl"
            for l in mf_p.read_text("utf-8").splitlines():
                if l.strip():
                    q = json.loads(l)
                    rows.append({"id": q["id"], "split": "test", "dx": q["dx"], "dy": q["dy"], "is_changed": False})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Export 3-tier RoMa v2 offline backward displacement fields for WallUnalignedCD.")
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--pack_dir", type=Path, default=PACK_DIR, help="Optional Stage-1 view_pack for Tier-3 wall-ridge rescue.")
    ap.add_argument("--roma_root", type=str, default=ROMA_ROOT, help="Optional local RoMa v2 bundle root (else uses installed `romav2`).")
    ap.add_argument("--out_dir", type=Path, default=ALIGN_DIR)
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "dev", "all"])
    ap.add_argument("--setting", default="fast", choices=["fast", "precise"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="Shard index/total for multi-GPU runs, e.g. 0/2.")
    ap.add_argument("--rescue_only", action="store_true", help="Only run Tier-3 wall-ridge rescue on failed/low-inlier files.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing per-pair .npz files.")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    s_idx, s_tot = [int(x) for x in args.shard.split("/")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for k, r in enumerate(_load_rows(args.data_root, args.split)) if k % s_tot == s_idx]

    mm_wall, p2i = None, {}
    if (args.pack_dir / "meta.json").is_file():
        meta = json.loads((args.pack_dir / "meta.json").read_text("utf-8"))
        mm_wall = np.memmap(args.pack_dir / "wall.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["wall"]))
        p2i = meta["pair_to_idx"]
        print(f"Loaded Stage-1 wall_prob memmap from {args.pack_dir} (Tier-3 wall-ridge rescue enabled)", flush=True)
    else:
        print("Stage-1 view_pack not found -> running Tier-1 RGB + Tier-2 CLAHE RoMa v2 only.", flush=True)

    aligner = None if args.rescue_only else DualRGBAlignerV3(args.roma_root, setting=args.setting, device="cuda:0")
    t0 = time.time()
    m_cnt = {"roma_rgb": 0, "roma_clahe": 0, "wall_ridge": 0, "identity": 0}

    for i, r in enumerate(rows, 1):
        u = r["id"]
        sp = np.array([r["dx"], r["dy"]], dtype=np.float32)
        out_f = args.out_dir / f"{u}.npz"

        if args.rescue_only:
            if not out_f.is_file():
                raise FileNotFoundError(f"Missing {out_f} for --rescue_only")
            with np.load(out_f) as z:
                res = {k: z[k] for k in z.files}
                res["aligned"] = bool(res["aligned"])
                res["method"] = str(res["method"])
                res["n_inliers"] = int(res["n_inliers"])
            if (not res["aligned"] or res["n_inliers"] < 15) and mm_wall is not None:
                ia = np.asarray(Image.open(args.data_root / "A" / f"{u}.png"), dtype=np.uint8)
                ib = np.asarray(Image.open(args.data_root / "B" / f"{u}.png"), dtype=np.uint8)
                va = np.asarray(Image.open(args.data_root / "valid_A" / f"{u}.png"), dtype=np.uint8)
                vb = np.asarray(Image.open(args.data_root / "valid_B" / f"{u}.png"), dtype=np.uint8)
                va64 = cv2.resize((va > 0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.90
                vb64 = cv2.resize((vb > 0).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > 0.90
                wa = np.array(mm_wall[p2i[f"{u}_A"]], dtype=np.float32)
                wb = np.array(mm_wall[p2i[f"{u}_B"]], dtype=np.float32)
                wr = _wall_ridge_fallback(ia, ib, va64, vb64, wa, wb, 125.0)
                if wr is not None:
                    res = wr
                    np.savez_compressed(
                        out_f,
                        flow_ba=res["flow_ba"].astype(np.float16),
                        flow_ab=res["flow_ab"].astype(np.float16),
                        valid_ba=res["valid_ba"].astype(bool),
                        conf_ba=(res["conf_ba"] * 255).clip(0, 255).round().astype(np.uint8),
                        cycle_m=res["cycle_m"].astype(np.float16),
                        aligned=np.bool_(res["aligned"]),
                        method=np.array(res["method"]),
                        n_inliers=np.int32(res["n_inliers"]),
                    )
            m_cnt[res["method"]] = m_cnt.get(res["method"], 0) + 1
        elif out_f.is_file() and not args.overwrite:
            with np.load(out_f) as z:
                m_cnt[str(z["method"])] = m_cnt.get(str(z["method"]), 0) + 1
            continue
        else:
            ia = np.asarray(Image.open(args.data_root / "A" / f"{u}.png"), dtype=np.uint8)
            ib = np.asarray(Image.open(args.data_root / "B" / f"{u}.png"), dtype=np.uint8)
            va = np.asarray(Image.open(args.data_root / "valid_A" / f"{u}.png"), dtype=np.uint8)
            vb = np.asarray(Image.open(args.data_root / "valid_B" / f"{u}.png"), dtype=np.uint8)
            wa = np.array(mm_wall[p2i[f"{u}_A"]], dtype=np.float32) if mm_wall is not None else None
            wb = np.array(mm_wall[p2i[f"{u}_B"]], dtype=np.float32) if mm_wall is not None else None
            res = aligner.align(ia, ib, va, vb, sp=sp, wall_a_256=wa, wall_b_256=wb)
            m_cnt[res["method"]] = m_cnt.get(res["method"], 0) + 1
            np.savez_compressed(
                out_f,
                flow_ba=res["flow_ba"].astype(np.float16),
                flow_ab=res["flow_ab"].astype(np.float16),
                valid_ba=res["valid_ba"].astype(bool),
                conf_ba=(res["conf_ba"] * 255).clip(0, 255).round().astype(np.uint8),
                cycle_m=res["cycle_m"].astype(np.float16),
                aligned=np.bool_(res["aligned"]),
                method=np.array(res["method"]),
                n_inliers=np.int32(res["n_inliers"]),
            )
        if i % 100 == 0 or i == len(rows):
            dt = time.time() - t0
            print(f"[shard {args.shard} {i}/{len(rows)}] {dt:.1f}s ({dt/i:.2f}s/pair) methods={m_cnt}", flush=True)


if __name__ == "__main__":
    main()
