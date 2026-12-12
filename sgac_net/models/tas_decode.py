"""TAS-Decode: Clean Zero-MLP Topology-Aware Submodular Centerline Decoder.

Completely replaces ad-hoc L-BFGS + 3-seed MLP stacking with a clean,
closed-form, physically interpretable 3-parameter geometric decoder:
  1. `tau_win`:   window-level stability gate on `p_win = 1 - p_scene[0]`
  2. `tau_pix`:   centerline seed probability threshold
  3. `tau_chunk`: minimum atomic 6.5m chunk score under greedy facility-location
                  submodular coverage (redundancy radius r_cover = 5.0m)

Directly converts native-B 128x128 change probabilities into crisp 1px
512x512 native-B skeletons / polylines aligned with the P@5m & F1@5m metric.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def _extract_atomic_chunks(skel: np.ndarray, dx4: float, dy4: float, chunk_m: float = 6.5):
    """Split a 128x128 binary skeleton into topologically contiguous ~6.5m atomic chunks."""
    if not skel.any():
        return []
    nb = cv2.filter2D(skel.astype(np.uint8), -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8))
    visited = np.zeros_like(skel, dtype=bool)
    ys, xs = np.where(skel)
    # Start tracing from endpoints first, then junctions/loops
    order = sorted(zip(ys.tolist(), xs.tolist()), key=lambda p: (nb[p[0], p[1]] != 1, p[0], p[1]))
    step_m = 0.5 * (dx4 + dy4)
    max_pts = max(3, int(round(chunk_m / max(step_m, 1e-4))))

    chunks = []
    H, W = skel.shape
    for sy, sx in order:
        if visited[sy, sx]:
            continue
        cur = [(sy, sx)]
        visited[sy, sx] = True
        y, x = sy, sx
        while True:
            nxt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and skel[ny, nx] and not visited[ny, nx]:
                        nxt = (ny, nx)
                        break
                if nxt is not None:
                    break
            if nxt is None:
                break
            visited[nxt[0], nxt[1]] = True
            cur.append(nxt)
            y, x = nxt
            if len(cur) >= max_pts:
                chunks.append(cur)
                cur = [nxt]
        if len(cur) >= 2 or (len(cur) == 1 and not chunks):
            chunks.append(cur)
    return chunks


def decode_one_tile(
    p_any: np.ndarray,
    p_early: np.ndarray,
    p_late: np.ndarray,
    p_ep: np.ndarray,
    p_win: float,
    dx: float,
    dy: float,
    tau_win: float = 0.25,
    tau_pix: float = 0.30,
    tau_chunk: float = 0.48,
    alpha_ep: float = 0.12,
    r_cover_m: float = 5.0,
) -> np.ndarray:
    """Decode one 128x128 prediction into a 512x512 native-B 1px skeleton mask."""
    if p_win < tau_win:
        return np.zeros((512, 512), dtype=bool)

    # Combined direction-aware centerline response
    p_comb = np.maximum(p_any, 0.85 * np.maximum(p_early, p_late))
    # Suppress noisy blurred tails slightly outside sharp endpoints
    p_sharp = np.clip(p_comb - alpha_ep * p_ep * (p_comb < 0.45), 0.0, 1.0)

    mask = p_sharp >= tau_pix
    if not mask.any():
        return np.zeros((512, 512), dtype=bool)

    # Light morphological closing to bridge 1-cell (2m) gaps before skeletonization
    mask_cl = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    skel = skeletonize(mask_cl)
    if not skel.any():
        return np.zeros((512, 512), dtype=bool)

    dx4, dy4 = dx * 4.0, dy * 4.0
    chunks = _extract_atomic_chunks(skel, dx4, dy4, chunk_m=6.5)
    if not chunks:
        return np.zeros((512, 512), dtype=bool)

    # Closed-form chunk quality score (zero MLPs!): weighted blend of peak, mean, and window confidence
    c_scores = []
    c_coords = []
    for ch in chunks:
        ys = np.array([p[0] for p in ch], dtype=np.int32)
        xs = np.array([p[1] for p in ch], dtype=np.int32)
        vals = p_comb[ys, xs]
        mean_v = float(vals.mean())
        p75_v = float(np.percentile(vals, 75))
        q = 0.55 * mean_v + 0.30 * p75_v + 0.15 * float(p_win)
        c_scores.append(q)
        c_coords.append(np.stack([ys * dy4, xs * dx4], axis=-1))  # meters

    # Greedy Submodular Facility-Location Selection (penalizes parallel duplicate strokes within r_cover_m)
    order = np.argsort(c_scores)[::-1]
    selected_mask = np.zeros((128, 128), dtype=bool)
    selected_pts = []
    for idx in order:
        q = c_scores[idx]
        if q < tau_chunk:
            break
        pts = c_coords[idx]
        if selected_pts:
            # Check fraction of chunk pixels already covered within r_cover_m by higher-scoring parallel strokes
            all_sel = np.concatenate(selected_pts, axis=0)
            dmin = np.sqrt(((pts[:, None, :] - all_sel[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)
            # Only penalize parallel non-contiguous redundancy (mean overlap > 80% within 4m)
            if float((dmin <= 0.8 * r_cover_m).mean()) > 0.85:
                continue
        for y, x in chunks[idx]:
            selected_mask[y, x] = True
        selected_pts.append(pts)

    if not selected_mask.any():
        return np.zeros((512, 512), dtype=bool)

    # Upsample cleanly to 512x512 native-B 1px centerline via distance-guided spline/skeletonization
    up = cv2.resize(selected_mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    up = cv2.dilate(up, np.ones((3, 3), np.uint8)) > 0
    return skeletonize(up)
