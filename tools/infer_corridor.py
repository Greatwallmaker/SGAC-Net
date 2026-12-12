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
except ImportError:
    rasterio = None
    Window = None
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

TIF_ROOT = Path(os.environ.get("SGAC_TIF_ROOT", "./data/corridors_raw_tif"))
AF_DATES = Path(os.environ.get("SGAC_DATE_MANIFEST", "./data/date_manifest.json"))
WALL_BASE = Path(os.environ.get("SGAC_WORKSPACE", "./workspace"))
DINOV3_DIR = os.environ.get("SGAC_DINOV3_DIR", "./weights/dinov3-vitl16-pretrain-sat493m")
HFDEPS_DIR = os.environ.get("SGAC_HFDEPS_DIR", "")
OUT_ROOT = WALL_BASE / "outputs/applications"

# Strictly unseen large multi-kilometer corridors (0% overlap with dataset_3799 train/val/sealed_test!)
UNSEEN_CORRIDORS = [
    {"tag": "01_Shanhaiguan_East", "name": "山海关关城东墙 (河北)", "en": "Shanhaiguan East Wall (Hebei)", "fid_prefix": "28585c5b26", "note": "Urban-heritage interface, 11yr"},
    {"tag": "02_Chengziyu",        "name": "城子峪长城 (河北)",     "en": "Chengziyu Wall (Hebei)",        "fid_prefix": "5ec659f43a", "note": "15yr long-span valley-ridge corridor"},
    {"tag": "03_Dongjiakou",       "name": "董家口长城 (河北)",     "en": "Dongjiakou Wall (Hebei)",       "fid_prefix": "b05af3d569", "note": "Famous heritage restoration corridor"},
    {"tag": "04_Shuangyi",         "name": "双义长城 (河北)",       "en": "Shuangyi Wall (Hebei)",         "fid_prefix": "a369731254", "note": "2.58x1.85km, 11 historical epochs"},
    {"tag": "05_Xiongerzhai8",     "name": "熊儿寨8段 (北京)",      "en": "Xiongerzhai Sec-8 (Beijing)",   "fid_prefix": "51292878e8", "note": "Beijing Pinggu, 14yr up to Oct 2025"},
    {"tag": "06_Donglingshan_NQi", "name": "东灵山北齐长城 (北京)",  "en": "Donglingshan N.Qi Wall (Beijing)","fid_prefix": "b39d7e0489", "note": "Cross-dynasty Northern Qi alpine wall"},
]


def load_models(device: str = "cuda", load_baselines: bool = True):
    enc = DINOv3WallEncoder(DINOV3_DIR, HFDEPS_DIR, unfreeze_last_n=0).to(device)
    st_enc = torch.load(WALL_BASE / "stage1_wall/best_wall_backbone.pt", map_location="cpu", weights_only=False)
    enc.load_state_dict(st_enc["model"] if "model" in st_enc else st_enc, strict=True)
    enc.eval()

    sgac = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).to(device)
    st_sg = torch.load(WALL_BASE / "outputs/wall/bidir/sgac_single_best.pt", map_location="cpu", weights_only=False)
    sgac.load_state_dict(st_sg["model"], strict=True)
    sgac.eval()
    sg_rep = json.loads((WALL_BASE / "outputs/wall/bidir/sgac_single_report.json").read_text("utf-8"))
    tas_cfg = sg_rep["locked_cfg"]

    baselines = {}
    if load_baselines:
        cg = build_sota_model("cgnet").to(device)
        cg.load_state_dict(torch.load(WALL_BASE / "outputs/wall/sota_baselines/cgnet/best.pt", map_location="cpu", weights_only=False))
        cg.eval()
        cg_rep = json.loads((WALL_BASE / "outputs/wall/sota_baselines/cgnet/report.json").read_text("utf-8"))
        baselines["cgnet"] = (cg, float(cg_rep["val_tuned"]["thr"]))

        su = DINOv3SiamUNet(sem_dim=128, f_dim=64).to(device)
        st_su = torch.load(WALL_BASE / "outputs/wall/dinov3_siamunet_raw_best.pt", map_location="cpu", weights_only=False)
        su.load_state_dict(st_su["model"] if "model" in st_su else st_su, strict=True)
        su.eval()
        su_rep = json.loads((WALL_BASE / "outputs/wall/dinov3_siamunet_raw_report.json").read_text("utf-8"))
        baselines["siamunet"] = (su, float(su_rep.get("best_thr", su_rep.get("locked_thr", 0.50))))

    return enc, sgac, tas_cfg, baselines


def _compute_gsd_m(src):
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
        W, H = min(sa.width, sb.width), min(sa.height, sb.height)
        dx, dy = _compute_gsd_m(sb)
        transform = sb.transform
        crs_str = str(sb.crs)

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

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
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

        chg_mask = (p_any >= tas_cfg["tau_pix"]) & valid_g
        # Remove tiny 1-2px mosaic specks (<5m)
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
            lon_c, lat_c = transform * (cx, cy)
            sh_m = float(np.median(np.hypot(fx_g[m_sk] * dx, fy_g[m_sk] * dy)))
            geo_chains = []
            for ch in chains_yx:
                simp = _rdp_simplify(ch, eps=0.35)
                if len(simp) >= 2:
                    geo_chains.append([
                        [round(float((transform * (float(x) * 4.0, float(y) * 4.0))[0]), 7),
                         round(float((transform * (float(x) * 4.0, float(y) * 4.0))[1]), 7)]
                        for y, x in simp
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
        fig, axes = plt.subplots(n_r, 5, figsize=(18, 3.6 * n_r), dpi=160)
        if n_r == 1:
            axes = axes[None, :]
        col_titles = [
            f"Raw T1 ({meta['date_a']})",
            f"Raw T2 ({meta['date_b']})",
            "DS-Align Warped T1 -> T2",
            "SGAC-Net (Ours: Red=Dis, Blue=Res)",
            "CGNet (JSTARS'23 Unaligned Baseline)",
        ]
        for r_i, ev in enumerate(pevs):
            im_a = _read_rgb_window(sa, ev["x0"], ev["y0"], 512)
            im_b = _read_rgb_window(sb, ev["x0"], ev["y0"], 512)
            # Warp im_a using DS-Align flow_ba!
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

            # CGNet overlay on T2
            ov_cg = im_b.astype(np.float32).copy()
            if ev["cg"] is not None:
                cg512 = cv2.resize(ev["cg"], (512, 512), interpolation=cv2.INTER_LINEAR) >= cg_thr
                ov_cg[cg512] = 0.30 * ov_cg[cg512] + 0.70 * np.array([255, 165, 0])
            ov_cg = np.clip(ov_cg, 0, 255).astype(np.uint8)

            imgs = [im_a, im_b, aw, ov_sg, ov_cg]
            for c_i, im in enumerate(imgs):
                axes[r_i, c_i].imshow(im)
                axes[r_i, c_i].axis("off")
                if r_i == 0:
                    axes[r_i, c_i].set_title(col_titles[c_i], fontsize=10.5, fontweight="bold")
            axes[r_i, 0].set_ylabel(f"#{r_i+1}\n{ev['len_m']:.0f}m\nsh={ev['shift_m']:.1f}m", fontsize=10, fontweight="bold")
        plt.suptitle(f"{meta['en']} — Top Detected Change Visual Verification ({meta['date_a']} -> {meta['date_b']})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / "top_changes_verification.jpg", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi_epoch", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    dj = json.loads(AF_DATES.read_text("utf-8"))
    by_fid = {}
    for r in dj["rows"]:
        fid = r["reference_id"]
        if (TIF_ROOT / r["source_id"] / "image.tif").exists() and str(r.get("date", "")).startswith("20"):
            by_fid.setdefault(fid, []).append(r)

    enc, sgac, tas_cfg, baselines = load_models("cuda", load_baselines=True)
    cg_thr = baselines["cgnet"][1]

    all_corridor_results = {}
    print("=== APPLICATION 1: STRICTLY UNSEEN 6 LARGE-SCENE MULTI-KM CORRIDORS ===", flush=True)
    for c in UNSEEN_CORRIDORS:
        fid = next(k for k in by_fid if k.startswith(c["fid_prefix"]))
        dated = sorted(by_fid[fid], key=lambda x: x["date"])
        s0, s1 = dated[0], dated[-1]
        tif_a = TIF_ROOT / s0["source_id"] / "image.tif"
        tif_b = TIF_ROOT / s1["source_id"] / "image.tif"
        out_dir = OUT_ROOT / "corridors" / c["tag"]
        out_dir.mkdir(parents=True, exist_ok=True)

        meta = {**c, "fid": fid, "n_dates": len(dated), "date_a": s0["date"], "date_b": s1["date"], "scene_a": s0["source_id"], "scene_b": s1["source_id"]}
        stats, geojson, maps = infer_pair_large_scene(tif_a, tif_b, enc, sgac, tas_cfg, baselines, stride=384, bs=6)
        (out_dir / "stats.json").write_text(json.dumps({**meta, **stats}, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "changes.geojson").write_text(json.dumps(geojson, indent=2, ensure_ascii=False), encoding="utf-8")
        save_corridor_visuals(out_dir, meta, stats, maps, tif_a, tif_b, cg_thr=cg_thr)
        all_corridor_results[c["tag"]] = {**meta, **stats}
        print(
            f"[{c['tag']:20s}] {s0['date']}->{s1['date']} | {stats['width_px']}x{stats['height_px']} ({stats['valid_area_km2']:.2f}km2, {stats['valid_tiles']} tiles, {stats['elapsed_sec']:.1f}s) | "
            f"Wall={stats['total_wall_m']:.0f}m Intact={stats['intact_wall_pct']:.1f}% | "
            f"SGAC chg={stats['sgac_change_total_m']:.0f}m ({stats['sgac_change_events']} ev, dis={stats['sgac_disappear_m']:.0f}m res={stats['sgac_restore_m']:.0f}m) | "
            f"AL med={stats['ds_align_shift_med_m']:.2f}m p90={stats['ds_align_shift_p90_m']:.2f}m | "
            f"CGNet={stats['cgnet_pred_total_m']:.0f}m SiamUNet={stats['siamunet_pred_total_m']:.0f}m",
            flush=True,
        )
    (OUT_ROOT / "corridors_summary.json").write_text(json.dumps(all_corridor_results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.multi_epoch:
        print("\n=== APPLICATION 2: MULTI-EPOCH LONGITUDINAL TIME-SERIES MONITORING ===", flush=True)
        me_targets = [
            ("Shanhaiguan_East_6epochs", "28585c5b26", [0, 1, 2, 3, 4, 5]),
            ("Shuangyi_6epochs",         "a369731254", [0, 2, 3, 5, 8, 10]),
            ("Xiongerzhai8_6epochs",     "51292878e8", [0, 2, 4, 6, 8, 10]),
        ]
        me_all = {}
        for tag, fpfx, idxs in me_targets:
            fid = next(k for k in by_fid if k.startswith(fpfx))
            dated = sorted(by_fid[fid], key=lambda x: x["date"])
            sel = [dated[min(i, len(dated) - 1)] for i in idxs]
            # Deduplicate in order
            uniq = []
            for x in sel:
                if not uniq or uniq[-1]["source_id"] != x["source_id"]:
                    uniq.append(x)
            steps = []
            for k in range(len(uniq) - 1):
                sa_r, sb_r = uniq[k], uniq[k + 1]
                st, _, _ = infer_pair_large_scene(
                    TIF_ROOT / sa_r["source_id"] / "image.tif",
                    TIF_ROOT / sb_r["source_id"] / "image.tif",
                    enc, sgac, tas_cfg, {}, stride=384, bs=6,
                )
                step_info = {
                    "interval": f"{sa_r['date']} -> {sb_r['date']}",
                    "date_a": sa_r["date"], "date_b": sb_r["date"],
                    "sgac_change_total_m": st["sgac_change_total_m"],
                    "sgac_disappear_m": st["sgac_disappear_m"],
                    "sgac_restore_m": st["sgac_restore_m"],
                    "sgac_change_events": st["sgac_change_events"],
                    "intact_wall_pct": st["intact_wall_pct"],
                    "ds_align_shift_med_m": st["ds_align_shift_med_m"],
                    "ds_align_shift_p90_m": st["ds_align_shift_p90_m"],
                }
                steps.append(step_info)
                print(f"  [{tag}] {step_info['interval']} | chg={step_info['sgac_change_total_m']:.0f}m (dis={step_info['sgac_disappear_m']:.0f}m, res={step_info['sgac_restore_m']:.0f}m, ev={step_info['sgac_change_events']}) | intact={step_info['intact_wall_pct']:.1f}% | sh={step_info['ds_align_shift_med_m']:.2f}m", flush=True)
            me_all[tag] = {"site": uniq[0]["site"], "dates": [x["date"] for x in uniq], "steps": steps}
        (OUT_ROOT / "multi_epoch_summary.json").write_text(json.dumps(me_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== LARGE-SCENE APPLICATION PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
