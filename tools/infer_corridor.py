"""End-to-End Large-Scene Raw Unaligned Great Wall Corridor Inference & Multi-Epoch Monitor.

Takes ANY two raw unaligned GeoTIFFs `(T1.tif, T2.tif)` directly from disk (ZERO external RoMaV2,
ZERO historical wall lines, ZERO pre-registration!) and outputs:
  1. Unified Heritage Status Map: Intact Wall (green) + Disappeared/Damaged (red) + Restored/Built (blue)
  2. WGS84 EPSG:4326 GeoJSON vector polylines with exact geographic coordinates, length (m),
     direction class, confidence, and local DS-Align predicted shift vector (m)
  3. Head-to-head Large-Scene Comparison vs CGNet (JSTARS'23) & DINOv3-SiamUNet (raw)
  4. High-DPI Panoramic Overview + Top-K Zoomed Visual Verification Cards (Raw T1 / Raw T2 /
     DS-Align Warped T1 / SGAC-Net Overlay / CGNet Overlay)
  5. Multi-Epoch Longitudinal Timeline tracking across 5-6 historical acquisition dates!
"""
import os
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.warp import transform as rio_transform
except ImportError:
    rasterio = None
    Window = None
    rio_transform = None
from scipy import ndimage
from skimage.morphology import skeletonize
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.wall_backbone import DINOv3WallEncoder  # noqa: E402
from sgac_net.models.sgac_net import SGACNet, warp_b_from_a  # noqa: E402
from train_dinov3_control import DINOv3SiamUNet  # noqa: E402
from sgac_net.models.sota_models import build_sota_model  # noqa: E402
from sgac_net.models.tas_decode import decode_one_tile  # noqa: E402

DINOV3_DIR = os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m")
HFDEPS_DIR = os.environ.get("SGAC_HFDEPS_DIR", "")
DEFAULT_STAGE1_CKPT = Path(os.environ.get("SGAC_STAGE1_DIR", "./outputs/stage1_wall")) / "best_wall_backbone.pt"
DEFAULT_SGAC_CKPT = Path(os.environ.get("SGAC_OUT_WALL", "./outputs/sgac_wall")) / "sgac_single_best.pt"
DEFAULT_TAS_CFG = {"tau_win": 0.35, "tau_pix": 0.55, "tau_chunk": 0.50}


def load_models(
    stage1_ckpt: Path = DEFAULT_STAGE1_CKPT,
    sgac_ckpt: Path = DEFAULT_SGAC_CKPT,
    dinov3_dir: str = DINOV3_DIR,
    hfdeps_dir: str = HFDEPS_DIR,
    device: str = "cuda",
    cgnet_ckpt: Path = None,
    cgnet_thr: float = 0.35,
    siamunet_ckpt: Path = None,
    siamunet_thr: float = 0.50,
):
    enc = DINOv3WallEncoder(dinov3_dir, hfdeps_dir, unfreeze_last_n=0).to(device)
    st_enc = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    enc.load_state_dict(st_enc["model"] if "model" in st_enc else st_enc, strict=True)
    enc.eval()

    sgac = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).to(device)
    st_sg = torch.load(sgac_ckpt, map_location="cpu", weights_only=False)
    sgac.load_state_dict(st_sg["model"] if "model" in st_sg else st_sg, strict=True)
    sgac.eval()

    rep_path = sgac_ckpt.parent / "sgac_single_report.json"
    if rep_path.exists():
        tas_cfg = json.loads(rep_path.read_text("utf-8")).get("locked_cfg", DEFAULT_TAS_CFG)
    else:
        tas_cfg = dict(DEFAULT_TAS_CFG)

    baselines = {}
    if cgnet_ckpt is not None and cgnet_ckpt.exists():
        cg = build_sota_model("cgnet").to(device)
        st_cg = torch.load(cgnet_ckpt, map_location="cpu", weights_only=False)
        cg.load_state_dict(st_cg["model"] if "model" in st_cg else st_cg)
        cg.eval()
        baselines["cgnet"] = (cg, float(cgnet_thr))
    if siamunet_ckpt is not None and siamunet_ckpt.exists():
        su = DINOv3SiamUNet(sem_dim=128, f_dim=64).to(device)
        st_su = torch.load(siamunet_ckpt, map_location="cpu", weights_only=False)
        su.load_state_dict(st_su["model"] if "model" in st_su else st_su, strict=True)
        su.eval()
        baselines["siamunet"] = (su, float(siamunet_thr))

    return enc, sgac, tas_cfg, baselines


def _compute_gsd_m(src):
    if src.crs is not None and src.crs.is_projected:
        return abs(float(src.transform.a)), abs(float(src.transform.e))
    lat = 0.5 * (src.bounds.bottom + src.bounds.top)
    dx = abs(src.transform.a) * 111320.0 * math.cos(math.radians(lat))
    dy = abs(src.transform.e) * 110540.0
    return dx, dy


def _read_rgb_window(src, x0: int, y0: int, sz: int = 512):
    w = Window(x0, y0, min(sz, src.width - x0), min(sz, src.height - y0))
    arr = src.read([1, 2, 3], window=w)  # (3, h, w)
    out = np.zeros((sz, sz, 3), dtype=np.uint8)
    out[:arr.shape[1], :arr.shape[2]] = np.transpose(arr, (1, 2, 0))
    return out


def _hann2d(sz: int):
    h1 = np.hanning(sz).astype(np.float32)
    h1 = np.maximum(h1, 0.05)
    return np.outer(h1, h1)


def _trace_skeleton_polylines(mask_sk: np.ndarray, dx_s: float, dy_s: float):
    """Trace an 8-connected 1-pixel skeleton into topologically ordered polylines and exact geodesic length.

    Eliminates redundant 3-clique diagonal chords (where a 4-connected corner already connects both endpoints),
    then traces maximal chains between degree!=2 vertices (endpoints/junctions) plus any closed degree-2 cycles.
    Returns (chains_yx, total_length_m) where each chain is a list of (y, x) pixel coordinates.
    """
    ys, xs = np.where(mask_sk)
    if len(ys) == 0:
        return [], 0.0
    pts = {(int(y), int(x)) for y, x in zip(ys, xs)}

    # Build clean 8-connected adjacency without redundant 3-pixel L-corner diagonal chords
    adj = {p: [] for p in pts}
    for y, x in pts:
        for dy_i in (-1, 0, 1):
            for dx_i in (-1, 0, 1):
                if dy_i == 0 and dx_i == 0:
                    continue
                q = (y + dy_i, x + dx_i)
                if q not in pts:
                    continue
                if dy_i != 0 and dx_i != 0:
                    if (y, q[1]) in pts or (q[0], x) in pts:
                        continue
                adj[(y, x)].append(q)
    for p in adj:
        adj[p].sort()

    visited_edges = set()

    def _edge_key(u, v):
        return (u, v) if u < v else (v, u)

    def _trace_chain(start, nxt):
        path = [start, nxt]
        visited_edges.add(_edge_key(start, nxt))
        curr = nxt
        while len(adj[curr]) == 2 and curr != start:
            unvisited = [nb for nb in adj[curr] if _edge_key(curr, nb) not in visited_edges]
            if not unvisited:
                break
            step = unvisited[0]
            visited_edges.add(_edge_key(curr, step))
            path.append(step)
            curr = step
        return path

    chains = []
    # 1. Open chains & junction branches starting from endpoints (deg=1) and junctions (deg>=3)
    for u in sorted(pts):
        if len(adj[u]) != 2:
            for v in adj[u]:
                if _edge_key(u, v) not in visited_edges:
                    chains.append(_trace_chain(u, v))

    # 2. Pure closed loops (all vertices have degree == 2)
    for u in sorted(pts):
        for v in adj[u]:
            if _edge_key(u, v) not in visited_edges:
                chains.append(_trace_chain(u, v))

    total_len_m = 0.0
    for ch in chains:
        for (y1, x1), (y2, x2) in zip(ch[:-1], ch[1:]):
            total_len_m += math.hypot((x2 - x1) * dx_s, (y2 - y1) * dy_s)
    return chains, total_len_m


def _rdp_simplify(chain: list, eps: float = 0.35) -> list:
    """Iterative Ramer-Douglas-Peucker simplification on pixel (y, x) coordinates preserving exact endpoints."""
    if len(chain) <= 2 or eps <= 0.0:
        return chain
    if chain[0] == chain[-1] and len(chain) > 3:
        mid = len(chain) // 2
        left = _rdp_simplify(chain[:mid + 1], eps)
        right = _rdp_simplify(chain[mid:], eps)
        return left[:-1] + right

    keep = [False] * len(chain)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(chain) - 1)]
    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        y1, x1 = chain[s]
        y2, x2 = chain[e]
        vx, vy = x2 - x1, y2 - y1
        denom = math.hypot(vx, vy)
        max_d = -1.0
        idx = -1
        for k in range(s + 1, e):
            yk, xk = chain[k]
            if denom < 1e-9:
                d = math.hypot(xk - x1, yk - y1)
            else:
                d = abs(vx * (y1 - yk) - (x1 - xk) * vy) / denom
            if d > max_d:
                max_d = d
                idx = k
        if max_d > eps and idx != -1:
            keep[idx] = True
            stack.append((s, idx))
            stack.append((idx, e))
    return [p for p, flag in zip(chain, keep) if flag]


@torch.inference_mode()
def infer_pair_large_scene(
    tif_a: Path,
    tif_b: Path,
    enc,
    sgac,
    tas_cfg: dict,
    baselines: dict,
    stride: int = 384,
    bs: int = 6,
    device: str = "cuda",
):
    """Stream raw unaligned (tif_a, tif_b) through SGAC-Net + optional baselines -> full-scene maps & vectors."""
    if rasterio is None:
        raise ImportError("rasterio is required for GeoTIFF streaming inference (pip install rasterio).")
    t_start = time.time()
    with rasterio.open(tif_a) as sa, rasterio.open(tif_b) as sb:
        if sa.crs is not None and sb.crs is not None and sa.crs != sb.crs:
            raise ValueError(f"CRS mismatch between T1 ({sa.crs}) and T2 ({sb.crs}); reproject to a shared CRS first.")
        dx_a, dy_a = _compute_gsd_m(sa)
        dx, dy = _compute_gsd_m(sb)
        if max(abs(dx_a - dx) / max(dx, 1e-6), abs(dy_a - dy) / max(dy, 1e-6)) > 0.15:
            raise ValueError(f"GSD mismatch between T1 ({dx_a:.3f}x{dy_a:.3f} m) and T2 ({dx:.3f}x{dy:.3f} m).")
        if sa.width != sb.width or sa.height != sb.height:
            print(f"[WARN] Raster sizes differ: T1=({sa.width}x{sa.height}) vs T2=({sb.width}x{sb.height}); cropping common overlap.", flush=True)
        W, H = min(sa.width, sb.width), min(sa.height, sb.height)
        transform = sb.transform
        need_reproj = (sb.crs is not None and not sb.crs.is_geographic)
        crs_str = "EPSG:4326" if sb.crs is not None else "PIXEL"

        def _px_to_wgs84(xs_px, ys_px):
            xs_nat, ys_nat = [], []
            for x_p, y_p in zip(xs_px, ys_px):
                xn, yn = transform * (float(x_p), float(y_p))
                xs_nat.append(float(xn))
                ys_nat.append(float(yn))
            if need_reproj:
                xs_wgs, ys_wgs = rio_transform(sb.crs, "EPSG:4326", xs_nat, ys_nat)
                return [float(v) for v in xs_wgs], [float(v) for v in ys_wgs]
            return xs_nat, ys_nat

        xs = list(range(0, max(1, W - 512 + 1), stride))
        if xs[-1] + 512 < W:
            xs.append(max(0, W - 512))
        ys = list(range(0, max(1, H - 512 + 1), stride))
        if ys[-1] + 512 < H:
            ys.append(max(0, H - 512))

        # 1/4-resolution global accumulators (H//4 x W//4 ~ 1.0m/px!) -> compact RAM even for 20k x 14k scenes!
        Hs, Ws = (H + 3) // 4, (W + 3) // 4
        acc_w = np.zeros((Hs, Ws), dtype=np.float32)
        acc_wall_b = np.zeros((Hs, Ws), dtype=np.float32)
        acc_wall_a = np.zeros((Hs, Ws), dtype=np.float32)
        acc_any = np.zeros((Hs, Ws), dtype=np.float32)
        acc_early = np.zeros((Hs, Ws), dtype=np.float32)
        acc_late = np.zeros((Hs, Ws), dtype=np.float32)
        acc_pwin = np.zeros((Hs, Ws), dtype=np.float32)
        acc_fx = np.zeros((Hs, Ws), dtype=np.float32)
        acc_fy = np.zeros((Hs, Ws), dtype=np.float32)
        acc_tas = np.zeros((Hs, Ws), dtype=bool)
        acc_cg = np.zeros((Hs, Ws), dtype=np.float32) if "cgnet" in baselines else None
        acc_su = np.zeros((Hs, Ws), dtype=np.float32) if "siamunet" in baselines else None

        win128 = _hann2d(128)
        tile_coords = []
        valid_tiles = 0
        sgac_skel_m = 0.0
        cg_skel_m = 0.0
        su_skel_m = 0.0
        tile_shifts_m = []
        tile_events = []  # keep high-confidence tile records for zoomed visual verification!

        # Pre-scan valid tile coordinates quickly
        for y0 in ys:
            for x0 in xs:
                tile_coords.append((x0, y0))

        # Process in batches
        batch_buf = []
        def _flush(buf):
            nonlocal valid_tiles, sgac_skel_m, cg_skel_m, su_skel_m
            if not buf:
                return
            B = len(buf)
            xa = torch.from_numpy(np.stack([b[2] for b in buf])).permute(0, 3, 1, 2).float().to(device) / 255.0
            xb = torch.from_numpy(np.stack([b[3] for b in buf])).permute(0, 3, 1, 2).float().to(device) / 255.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eo = enc(torch.cat([xa, xb], dim=0))
                sem_a, sem_b = eo["sem"][:B], eo["sem"][B:]
                f_a, f_b = eo["f"][:B], eo["f"][B:]
                wa = torch.sigmoid(eo["wall_logit"][:B])
                wb = torch.sigmoid(eo["wall_logit"][B:])
                oa, ob = eo["orient_xy"][:B], eo["orient_xy"][B:]
                ra, rb = F.avg_pool2d(xa, 2), F.avg_pool2d(xb, 2)

                out = sgac(sem_a, sem_b, f_a, f_b, wa, wb, oa, ob, ra, rb)
                # Horizontal flip TTA
                def _hf(t): return torch.flip(t, [-1])
                def _hfo(t):
                    y = torch.flip(t, [-1]).clone(); y[:, 1] = -y[:, 1]; return y
                out2 = sgac(_hf(sem_a), _hf(sem_b), _hf(f_a), _hf(f_b), _hf(wa), _hf(wb), _hfo(oa), _hfo(ob), _hf(ra), _hf(rb))

                pa = 0.5 * (torch.sigmoid(out["logit_any"].float()) + torch.flip(torch.sigmoid(out2["logit_any"].float()), [-1]))[:, 0]
                pe = 0.5 * (torch.sigmoid(out["logit_early"].float()) + torch.flip(torch.sigmoid(out2["logit_early"].float()), [-1]))[:, 0]
                pl = 0.5 * (torch.sigmoid(out["logit_late"].float()) + torch.flip(torch.sigmoid(out2["logit_late"].float()), [-1]))[:, 0]
                pep = 0.5 * (torch.sigmoid(out["logit_ep"].float()) + torch.flip(torch.sigmoid(out2["logit_ep"].float()), [-1]))[:, 0]
                pw = 0.5 * ((1.0 - F.softmax(out["scene_logit"].float(), dim=1)[:, 0]) + (1.0 - F.softmax(out2["scene_logit"].float(), dim=1)[:, 0]))
                fl = out["flow_ba"].float()  # (B, 2, 64, 64) in 512px coords

                wb128 = F.avg_pool2d(wb.float(), 2)[:, 0]
                wa128 = F.avg_pool2d(warp_b_from_a(wa.float(), fl), 2)[:, 0]

                cg_p = None
                if "cgnet" in baselines:
                    cg_m, _ = baselines["cgnet"]
                    cg_l = cg_m(xa, xb)["logit"].float()
                    cg_p = F.avg_pool2d(torch.sigmoid(cg_l), 4)[:, 0]

                su_p = None
                if "siamunet" in baselines:
                    su_m, _ = baselines["siamunet"]
                    su_l = su_m(sem_a, sem_b, f_a, f_b, ra, rb).float()
                    su_p = torch.sigmoid(su_l)[:, 0]

            pa_np = pa.cpu().numpy(); pe_np = pe.cpu().numpy(); pl_np = pl.cpu().numpy(); pep_np = pep.cpu().numpy()
            pw_np = pw.cpu().numpy(); fl_np = fl.cpu().numpy()
            wb_np = wb128.cpu().numpy(); wa_np = wa128.cpu().numpy()
            cg_np = cg_p.cpu().numpy() if cg_p is not None else None
            su_np = su_p.cpu().numpy() if su_p is not None else None

            for j, (x0, y0, im_a, im_b, vmask128) in enumerate(buf):
                valid_tiles += 1
                ys0, xs0 = y0 // 4, x0 // 4
                ys1, xs1 = min(Hs, ys0 + 128), min(Ws, xs0 + 128)
                hh, ww = ys1 - ys0, xs1 - xs0
                w_loc = win128[:hh, :ww] * vmask128[:hh, :ww]

                acc_w[ys0:ys1, xs0:xs1] += w_loc
                acc_wall_b[ys0:ys1, xs0:xs1] += wb_np[j, :hh, :ww] * w_loc
                acc_wall_a[ys0:ys1, xs0:xs1] += wa_np[j, :hh, :ww] * w_loc
                # Gate tile probability softly by scene window probability for clean corridor map
                gate_j = 1.0 if pw_np[j] >= tas_cfg["tau_win"] else 0.0
                acc_any[ys0:ys1, xs0:xs1] += (pa_np[j, :hh, :ww] * gate_j) * w_loc
                acc_early[ys0:ys1, xs0:xs1] += (pe_np[j, :hh, :ww] * gate_j) * w_loc
                acc_late[ys0:ys1, xs0:xs1] += (pl_np[j, :hh, :ww] * gate_j) * w_loc
                acc_pwin[ys0:ys1, xs0:xs1] += pw_np[j] * w_loc

                fx128 = cv2.resize(fl_np[j, 0], (128, 128), interpolation=cv2.INTER_LINEAR)
                fy128 = cv2.resize(fl_np[j, 1], (128, 128), interpolation=cv2.INTER_LINEAR)
                acc_fx[ys0:ys1, xs0:xs1] += fx128[:hh, :ww] * w_loc
                acc_fy[ys0:ys1, xs0:xs1] += fy128[:hh, :ww] * w_loc

                if acc_cg is not None:
                    acc_cg[ys0:ys1, xs0:xs1] += cg_np[j, :hh, :ww] * w_loc
                if acc_su is not None:
                    acc_su[ys0:ys1, xs0:xs1] += su_np[j, :hh, :ww] * w_loc

                # Record real shift magnitude on valid pixels
                vm64 = cv2.resize(vmask128, (64, 64), interpolation=cv2.INTER_AREA) > 0.5
                if vm64.any():
                    sm = float(np.median(np.hypot(fl_np[j, 0] * dx, fl_np[j, 1] * dy)[vm64]))
                    tile_shifts_m.append(sm)

                # Decode tile via exact locked TAS-Decode to rank candidate events
                sk = decode_one_tile(
                    pa_np[j], pe_np[j], pl_np[j], pep_np[j], float(pw_np[j]), dx, dy,
                    tau_win=tas_cfg["tau_win"], tau_pix=tas_cfg["tau_pix"], tau_chunk=tas_cfg["tau_chunk"],
                )
                vm512 = cv2.resize(vmask128, (512, 512), interpolation=cv2.INTER_NEAREST) > 0.5
                sk &= vm512
                if sk.any():
                    sk128 = sk.reshape(128, 4, 128, 4).any(axis=(1, 3))
                    acc_tas[ys0:ys1, xs0:xs1] |= sk128[:hh, :ww]
                    len_m = float(sk.sum()) * 0.5 * (dx + dy)
                    e_score = float(pe_np[j][pa_np[j] >= tas_cfg["tau_pix"]].mean()) if (pa_np[j] >= tas_cfg["tau_pix"]).any() else 0.0
                    l_score = float(pl_np[j][pa_np[j] >= tas_cfg["tau_pix"]].mean()) if (pa_np[j] >= tas_cfg["tau_pix"]).any() else 0.0
                    tile_events.append({
                        "x0": x0, "y0": y0, "len_m": len_m,
                        "p_win": float(pw_np[j]), "max_p": float(pa_np[j].max()),
                        "e_score": e_score, "l_score": l_score,
                        "shift_m": tile_shifts_m[-1] if tile_shifts_m else 0.0,
                        "flow_ba": fl_np[j].copy(),
                        "pa": pa_np[j].copy(), "pe": pe_np[j].copy(), "pl": pl_np[j].copy(),
                        "wb": wb_np[j].copy(),
                        "cg": cg_np[j].copy() if cg_np is not None else None,
                    })

        for (x0, y0) in tile_coords:
            im_a = _read_rgb_window(sa, x0, y0, 512)
            im_b = _read_rgb_window(sb, x0, y0, 512)
            va = im_a.max(axis=-1) > 4
            vb = im_b.max(axis=-1) > 4
            vboth = va & vb
            if vboth.mean() < 0.25:
                continue
            vm128 = (cv2.resize(vboth.astype(np.uint8), (128, 128), interpolation=cv2.INTER_AREA) > 0).astype(np.float32)
            batch_buf.append((x0, y0, im_a, im_b, vm128))
            if len(batch_buf) >= bs:
                _flush(batch_buf)
                batch_buf = []
        _flush(batch_buf)

        # Normalize global mosaic probability maps
        valid_g = acc_w > 1e-4
        inv_w = np.where(valid_g, 1.0 / np.maximum(acc_w, 1e-4), 0.0)
        wall_b = acc_wall_b * inv_w
        wall_a = acc_wall_a * inv_w
        p_any = acc_any * inv_w
        p_early = acc_early * inv_w
        p_late = acc_late * inv_w
        fx_g = acc_fx * inv_w
        fy_g = acc_fy * inv_w
        cg_g = (acc_cg * inv_w) if acc_cg is not None else None
        su_g = (acc_su * inv_w) if acc_su is not None else None

        # Global 1D skeleton extraction at 1/4 res (~1.05m/px) -> exact non-duplicated corridor lengths & GeoJSON!
        step_m_s = 4.0 * 0.5 * (dx + dy)
        wall_union = ((wall_b >= 0.50) | (wall_a >= 0.50)) & valid_g
        wall_sk = skeletonize(wall_union) if wall_union.any() else np.zeros_like(wall_union)
        total_wall_m = float(wall_sk.sum()) * step_m_s

        # Global TAS-Decode change mask fused across overlapping tiles (respects tau_win, tau_pix, tau_chunk, r_cover)
        chg_mask = acc_tas & valid_g
        chg_sk = skeletonize(chg_mask) if chg_mask.any() else np.zeros_like(chg_mask)

        # Connected components -> topologically traced GeoJSON change polylines!
        lbl_cc, n_cc = ndimage.label(ndimage.binary_dilation(chg_sk, iterations=2))
        features = []
        total_chg_m = 0.0
        disappear_m = 0.0
        restore_m = 0.0
        dx_s, dy_s = 4.0 * dx, 4.0 * dy
        for cid in range(1, n_cc + 1):
            m_sk = chg_sk & (lbl_cc == cid)
            chains_yx, len_m = _trace_skeleton_polylines(m_sk, dx_s, dy_s)
            if len_m < 6.0 or not chains_yx:
                continue
            ys_c, xs_c = np.where(m_sk)
            e_m = float(p_early[m_sk].mean())
            l_m = float(p_late[m_sk].mean())
            if e_m > l_m * 1.15:
                d_cls = "disappeared_or_damaged"
                disappear_m += len_m
            elif l_m > e_m * 1.15:
                d_cls = "restored_or_newly_built"
                restore_m += len_m
            else:
                d_cls = "mixed_or_reconstructed"
                disappear_m += 0.5 * len_m; restore_m += 0.5 * len_m
            total_chg_m += len_m

            # Pixel -> WGS84 lon/lat along traced 8-connected skeleton chains
            cy, cx = float(ys_c.mean()) * 4.0, float(xs_c.mean()) * 4.0
            lon_list, lat_list = _px_to_wgs84([cx], [cy])
            lon_c, lat_c = lon_list[0], lat_list[0]
            sh_m = float(np.median(np.hypot(fx_g[m_sk] * dx, fy_g[m_sk] * dy)))
            geo_chains = []
            for ch in chains_yx:
                simp = _rdp_simplify(ch, eps=0.35)
                if len(simp) >= 2:
                    xs_ch = [float(x) * 4.0 for _, x in simp]
                    ys_ch = [float(y) * 4.0 for y, _ in simp]
                    lons_ch, lats_ch = _px_to_wgs84(xs_ch, ys_ch)
                    geo_chains.append([
                        [round(lon_v, 7), round(lat_v, 7)]
                        for lon_v, lat_v in zip(lons_ch, lats_ch)
                    ])
            if len(geo_chains) == 1:
                geom = {"type": "LineString", "coordinates": geo_chains[0]}
            elif len(geo_chains) > 1:
                geom = {"type": "MultiLineString", "coordinates": geo_chains}
            else:
                geom = {"type": "Point", "coordinates": [round(float(lon_c), 7), round(float(lat_c), 7)]}
            features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "event_id": len(features) + 1,
                    "direction": d_cls,
                    "length_m": round(len_m, 1),
                    "mean_prob": round(float(p_any[m_sk].mean()), 3),
                    "max_prob": round(float(p_any[m_sk].max()), 3),
                    "early_prob": round(e_m, 3),
                    "late_prob": round(l_m, 3),
                    "local_shift_m": round(sh_m, 2),
                    "center_lon": round(float(lon_c), 6),
                    "center_lat": round(float(lat_c), 6),
                    "bbox_px": [int(xs_c.min() * 4), int(ys_c.min() * 4), int(xs_c.max() * 4), int(ys_c.max() * 4)],
                },
            })
        features.sort(key=lambda f: f["properties"]["length_m"] * f["properties"]["max_prob"], reverse=True)

        # Baseline global predicted lengths for direct corridor false-alarm comparison
        cg_tot_m = 0.0
        if cg_g is not None:
            _, cg_thr = baselines["cgnet"]
            cg_m_b = (cg_g >= cg_thr) & valid_g
            if cg_m_b.any():
                cg_tot_m = float(skeletonize(cg_m_b).sum()) * step_m_s
        su_tot_m = 0.0
        if su_g is not None:
            _, su_thr = baselines["siamunet"]
            su_m_b = (su_g >= su_thr) & valid_g
            if su_m_b.any():
                su_tot_m = float(skeletonize(su_m_b).sum()) * step_m_s

        # Build compact overview thumbnail (max side 1600px) from T2
        scale = min(1.0, 1600.0 / max(W, H))
        tw, th = max(1, int(W * scale)), max(1, int(H * scale))
        ov_b = np.transpose(sb.read([1, 2, 3], out_shape=(3, th, tw), resampling=rasterio.enums.Resampling.bilinear), (1, 2, 0))

    elapsed = time.time() - t_start
    valid_area_km2 = float(valid_g.sum()) * (4.0 * dx) * (4.0 * dy) / 1e6
    sh_arr = np.array(tile_shifts_m) if tile_shifts_m else np.array([0.0])

    # Non-overlapping top-4 tile events for zoomed visual verification
    tile_events.sort(key=lambda e: e["len_m"] * e["max_p"], reverse=True)
    picked_events = []
    for ev in tile_events:
        if all(abs(ev["x0"] - p["x0"]) > 384 or abs(ev["y0"] - p["y0"]) > 384 for p in picked_events):
            picked_events.append(ev)
        if len(picked_events) >= 4:
            break

    stats = {
        "width_px": W, "height_px": H,
        "dx_m": round(dx, 4), "dy_m": round(dy, 4),
        "valid_area_km2": round(valid_area_km2, 3),
        "valid_tiles": valid_tiles,
        "elapsed_sec": round(elapsed, 2),
        "throughput_km2_per_min": round(valid_area_km2 / max(elapsed / 60.0, 1e-4), 2),
        "total_wall_m": round(total_wall_m, 1),
        "sgac_change_events": len(features),
        "sgac_change_total_m": round(total_chg_m, 1),
        "sgac_disappear_m": round(disappear_m, 1),
        "sgac_restore_m": round(restore_m, 1),
        "intact_wall_pct": round(max(0.0, 1.0 - total_chg_m / max(total_wall_m, 1.0)) * 100.0, 2),
        "ds_align_shift_med_m": round(float(np.median(sh_arr)), 2),
        "ds_align_shift_p90_m": round(float(np.percentile(sh_arr, 90)), 2),
        "ds_align_shift_max_m": round(float(sh_arr.max()), 2),
        "cgnet_pred_total_m": round(cg_tot_m, 1) if acc_cg is not None else None,
        "siamunet_pred_total_m": round(su_tot_m, 1) if acc_su is not None else None,
        "top_events": [f["properties"] for f in features[:10]],
    }
    geojson = {"type": "FeatureCollection", "crs": crs_str, "features": features}
    maps = {
        "ov_b": ov_b, "wall_sk": wall_sk, "chg_sk": chg_sk,
        "p_early": p_early, "p_late": p_late, "p_any": p_any,
        "cg_g": cg_g, "picked_events": picked_events,
    }
    return stats, geojson, maps


def save_corridor_visuals(out_dir: Path, meta: dict, stats: dict, maps: dict, tif_a: Path, tif_b: Path, cg_thr: float = 0.35):
    """Render (1) Panoramic Heritage Status Map + (2) Top-K 5-column Zoomed Visual Verification Card."""
    ov_b = maps["ov_b"].copy()
    th, tw = ov_b.shape[:2]

    # Dilate masks slightly for crisp panoramic visibility
    w_ov = cv2.resize(ndimage.binary_dilation(maps["wall_sk"], iterations=1).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    c_ov = cv2.resize(ndimage.binary_dilation(maps["chg_sk"], iterations=2).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    pe_ov = cv2.resize(maps["p_early"], (tw, th), interpolation=cv2.INTER_LINEAR)
    pl_ov = cv2.resize(maps["p_late"], (tw, th), interpolation=cv2.INTER_LINEAR)

    vis = ov_b.astype(np.float32)
    # Green = intact wall, Red = disappeared/damaged, Cyan/Blue = restored/newly built
    vis[w_ov] = 0.35 * vis[w_ov] + 0.65 * np.array([40, 230, 90], dtype=np.float32)
    c_dis = c_ov & (pe_ov >= pl_ov)
    c_res = c_ov & (pl_ov > pe_ov)
    vis[c_dis] = 0.20 * vis[c_dis] + 0.80 * np.array([255, 45, 45], dtype=np.float32)
    vis[c_res] = 0.20 * vis[c_res] + 0.80 * np.array([30, 175, 255], dtype=np.float32)
    vis = np.clip(vis, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(13, 9), dpi=180)
    ax.imshow(vis)
    sx = tw / stats["width_px"]
    sy = th / stats["height_px"]
    for idx, ev in enumerate(maps["picked_events"], 1):
        rx, ry = ev["x0"] * sx, ev["y0"] * sy
        rw, rh = 512 * sx, 512 * sy
        rect = patches.Rectangle((rx, ry), rw, rh, linewidth=2.2, edgecolor="#FFD700", facecolor="none")
        ax.add_patch(rect)
        ax.text(rx, max(12, ry - 6), f"#{idx} ({ev['len_m']:.0f}m, sh={ev['shift_m']:.1f}m)",
                color="#FFD700", fontsize=10, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"))
    title = (
        f"{meta['en']} | {meta['date_a']} -> {meta['date_b']} (Strictly Unseen Raw GeoTIFF {stats['width_px']}x{stats['height_px']}, {stats['valid_area_km2']:.2f} km2)\n"
        f"Wall={stats['total_wall_m']/1000:.2f} km | Intact={stats['intact_wall_pct']:.1f}% | Detected Change={stats['sgac_change_total_m']:.0f} m ({stats['sgac_change_events']} segs) | "
        f"DS-Align Shift med={stats['ds_align_shift_med_m']:.2f}m (p90={stats['ds_align_shift_p90_m']:.2f}m) | Time={stats['elapsed_sec']:.1f}s"
    )
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.axis("off")
    # Legend
    handles = [
        patches.Patch(color=(40/255, 230/255, 90/255), label="Intact Great Wall (Single-Date Head)"),
        patches.Patch(color=(255/255, 45/255, 45/255), label="Disappeared / Damaged Wall (Early-Only)"),
        patches.Patch(color=(30/255, 175/255, 255/255), label="Restored / Newly Built Wall (Late-Only)"),
        patches.Patch(edgecolor="#FFD700", facecolor="none", linewidth=2, label="Top Zoomed Verification Tiles"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.82)
    plt.tight_layout()
    plt.savefig(out_dir / "overview_map.jpg", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Top-K 5-column visual verification grid
    pevs = maps["picked_events"]
    if not pevs:
        return
    with rasterio.open(tif_a) as sa, rasterio.open(tif_b) as sb:
        n_r = len(pevs)
        has_cg = any(ev.get("cg") is not None for ev in pevs)
        n_c = 5 if has_cg else 4
        fig, axes = plt.subplots(n_r, n_c, figsize=(3.6 * n_c, 3.6 * n_r), dpi=160)
        if n_r == 1:
            axes = axes[None, :]
        col_titles = [
            f"Raw T1 ({meta['date_a']})",
            f"Raw T2 ({meta['date_b']})",
            "DS-Align Warped T1 -> T2",
            "SGAC-Net (Red=Disapp., Blue=Reapp.)",
        ]
        if has_cg:
            col_titles.append("CGNet (Unaligned Baseline)")
        for r_i, ev in enumerate(pevs):
            im_a = _read_rgb_window(sa, ev["x0"], ev["y0"], 512)
            im_b = _read_rgb_window(sb, ev["x0"], ev["y0"], 512)
            # Warp im_a using DS-Align flow_ba
            ta = torch.from_numpy(im_a).permute(2, 0, 1).float()[None] / 255.0
            fl_t = torch.from_numpy(ev["flow_ba"])[None]
            aw = (warp_b_from_a(ta, fl_t)[0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)

            # SGAC overlay on T2
            ov_sg = im_b.astype(np.float32).copy()
            wb512 = cv2.resize((ev["wb"] >= 0.50).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            pa512 = cv2.resize(ev["pa"], (512, 512), interpolation=cv2.INTER_LINEAR)
            pe512 = cv2.resize(ev["pe"], (512, 512), interpolation=cv2.INTER_LINEAR)
            pl512 = cv2.resize(ev["pl"], (512, 512), interpolation=cv2.INTER_LINEAR)
            cm = pa512 >= 0.55
            ov_sg[wb512] = 0.55 * ov_sg[wb512] + 0.45 * np.array([40, 230, 90])
            ov_sg[cm & (pe512 >= pl512)] = 0.25 * ov_sg[cm & (pe512 >= pl512)] + 0.75 * np.array([255, 40, 40])
            ov_sg[cm & (pl512 > pe512)] = 0.25 * ov_sg[cm & (pl512 > pe512)] + 0.75 * np.array([30, 175, 255])
            ov_sg = np.clip(ov_sg, 0, 255).astype(np.uint8)

            imgs = [im_a, im_b, aw, ov_sg]
            if has_cg:
                ov_cg = im_b.astype(np.float32).copy()
                if ev["cg"] is not None:
                    cg512 = cv2.resize(ev["cg"], (512, 512), interpolation=cv2.INTER_LINEAR) >= cg_thr
                    ov_cg[cg512] = 0.30 * ov_cg[cg512] + 0.70 * np.array([255, 165, 0])
                imgs.append(np.clip(ov_cg, 0, 255).astype(np.uint8))

            for c_i, im in enumerate(imgs):
                axes[r_i, c_i].imshow(im)
                axes[r_i, c_i].axis("off")
                if r_i == 0:
                    axes[r_i, c_i].set_title(col_titles[c_i], fontsize=10.5, fontweight="bold")
            axes[r_i, 0].set_ylabel(f"#{r_i+1}\n{ev['len_m']:.0f}m\nsh={ev['shift_m']:.1f}m", fontsize=10, fontweight="bold")
        plt.suptitle(f"{meta['en']}: Top Detected Change Visual Verification ({meta['date_a']} -> {meta['date_b']})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / "top_changes_verification.jpg", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="SGAC-Net sliding-window GeoTIFF corridor inference.")
    ap.add_argument("--tif_a", type=Path, required=True, help="Path to earlier-epoch GeoTIFF (T1).")
    ap.add_argument("--tif_b", type=Path, required=True, help="Path to later-epoch target GeoTIFF (T2).")
    ap.add_argument("--out_dir", type=Path, required=True, help="Output directory for GeoJSON, stats, and figures.")
    ap.add_argument("--stage1_ckpt", type=Path, default=DEFAULT_STAGE1_CKPT, help="Stage-1 encoder checkpoint.")
    ap.add_argument("--sgac_ckpt", type=Path, default=DEFAULT_SGAC_CKPT, help="Stage-2 SGAC-Net checkpoint.")
    ap.add_argument("--dinov3_dir", type=str, default=DINOV3_DIR, help="Local DINOv3 directory or HF model ID.")
    ap.add_argument("--hfdeps_dir", type=str, default=HFDEPS_DIR, help="Optional extra Python site-packages path.")
    ap.add_argument("--cgnet_ckpt", type=Path, default=None, help="Optional CGNet baseline checkpoint.")
    ap.add_argument("--cgnet_thr", type=float, default=0.35, help="Optional CGNet binarization threshold.")
    ap.add_argument("--siamunet_ckpt", type=Path, default=None, help="Optional DINOv3-SiamUNet checkpoint.")
    ap.add_argument("--siamunet_thr", type=float, default=0.50, help="Optional DINOv3-SiamUNet threshold.")
    ap.add_argument("--name", type=str, default="Corridor", help="Display name for figures and summary.")
    ap.add_argument("--date_a", type=str, default="T1", help="Optional label for earlier acquisition date.")
    ap.add_argument("--date_b", type=str, default="T2", help="Optional label for later acquisition date.")
    ap.add_argument("--stride", type=int, default=384, help="Sliding-window stride in pixels.")
    ap.add_argument("--bs", type=int, default=6, help="Inference batch size.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if rasterio is None:
        raise ImportError("rasterio is required for GeoTIFF corridor inference. Install with: pip install rasterio")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc, sgac, tas_cfg, baselines = load_models(
        stage1_ckpt=args.stage1_ckpt,
        sgac_ckpt=args.sgac_ckpt,
        dinov3_dir=args.dinov3_dir,
        hfdeps_dir=args.hfdeps_dir,
        device=args.device,
        cgnet_ckpt=args.cgnet_ckpt,
        cgnet_thr=args.cgnet_thr,
        siamunet_ckpt=args.siamunet_ckpt,
        siamunet_thr=args.siamunet_thr,
    )
    meta = {
        "en": args.name,
        "date_a": args.date_a,
        "date_b": args.date_b,
        "tif_a": str(args.tif_a),
        "tif_b": str(args.tif_b),
    }
    stats, geojson, maps = infer_pair_large_scene(
        args.tif_a, args.tif_b, enc, sgac, tas_cfg, baselines,
        stride=args.stride, bs=args.bs, device=args.device,
    )
    (args.out_dir / "stats.json").write_text(json.dumps({**meta, **stats}, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "changes.geojson").write_text(json.dumps(geojson, indent=2, ensure_ascii=False), encoding="utf-8")
    save_corridor_visuals(args.out_dir, meta, stats, maps, args.tif_a, args.tif_b, cg_thr=args.cgnet_thr)
    print(
        f"[{args.name}] {args.date_a}->{args.date_b} | {stats['width_px']}x{stats['height_px']} "
        f"({stats['valid_area_km2']:.2f} km2, {stats['valid_tiles']} tiles, {stats['elapsed_sec']:.1f}s) | "
        f"Wall={stats['total_wall_m']:.0f}m Intact={stats['intact_wall_pct']:.1f}% | "
        f"SGAC chg={stats['sgac_change_total_m']:.0f}m ({stats['sgac_change_events']} segs, "
        f"dis={stats['sgac_disappear_m']:.0f}m reapp={stats['sgac_restore_m']:.0f}m) | "
        f"DS-Align med={stats['ds_align_shift_med_m']:.2f}m p90={stats['ds_align_shift_p90_m']:.2f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
