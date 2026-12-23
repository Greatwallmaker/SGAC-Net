"""Post-Classification Extract-then-Compare Baseline using SGAC-Seg on WallUnalignedCD.

Extracts T1 and T2 single-date wall centerlines independently using `SGACSegEndToEnd`
(trained by `tools/train_sgac_seg.py`), aligns T1 wall probability maps onto the native T2
grid under up to four alignment regimes (`raw`, `romav2`, `dsalign`, `oracle_gt`), and
evaluates physical-meter buffer differencing under both:
  (A) fixed evaluation tolerance (`r_cmp = 5.0 m`, `tau_w = 0.50`, tuning `min_cc_px` on val), and
  (B) validation-tuned `(tau_w, r_cmp_m, min_cc_px)`.
"""
from __future__ import annotations

import argparse
import json
import os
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_paired_bootstrap import pair_counts, paired_bootstrap, preload_gt  # noqa: E402
from sgac_net.models.sgac_net import SGACNet, warp_b_from_a  # noqa: E402
from sgac_net.utils.eval_metrics import evaluate_predictions  # noqa: E402
from train_dinov3_control import ALIGN_DIR  # noqa: E402
from train_dinov3_fdaf_cldice import (  # noqa: E402
    build_gt_cache,
    build_wall_strata,
    eval_exact_topo,
    eval_wall_strata,
)
from train_sgac_seg import OUT_BASE as SEG_OUT_BASE  # noqa: E402
from train_sgac_seg import SGACSegEndToEnd  # noqa: E402
from train_wall import (  # noqa: E402
    DATA_ROOT,
    OUT_BASE as WALL_OUT_BASE,
    PACK_DIR,
    WallSGACDataset,
    _load_jsonl,
    decode_pred_dict,
)


def phys_buffer(mask_bool: np.ndarray, dx: float, dy: float, radius_m: float) -> np.ndarray:
    if not mask_bool.any():
        return np.zeros_like(mask_bool, dtype=bool)
    dist = distance_transform_edt(~mask_bool, sampling=(dy, dx))
    return dist <= radius_m


def warp_map_512(arr512: np.ndarray, flow_ba_64: np.ndarray, is_mask: bool = False) -> np.ndarray:
    """Warp a 512x512 T1 array onto the native T2 grid using backward flow_ba (2, 64, 64)."""
    t_arr = torch.from_numpy(arr512.astype(np.float32))[None, None]
    t_fl = torch.from_numpy(flow_ba_64.astype(np.float32))[None]
    w = warp_b_from_a(t_arr, t_fl)[0, 0].numpy()
    return (w > 0.5).astype(np.float32) if is_mask else w


@torch.inference_mode()
def infer_sgac_seg_probs(rows: list[dict], data_root: Path, seg_ckpt: Path, device: torch.device, bs: int = 16) -> tuple[dict, dict]:
    """Run SGAC-Seg with 2-way horizontal flip TTA on both T1 (A) and T2 (B) views."""
    ckpt = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = SGACSegEndToEnd(unfreeze_last_n=6).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    needed = []
    seen = set()
    for r in rows:
        for side in ("A", "B"):
            p = str(data_root / side / f"{r['id']}.png")
            if p not in seen:
                seen.add(p)
                needed.append(p)
    print(f"[SGAC-Seg] Running TTA inference on {len(needed)} unique 512x512 views...", flush=True)
    t0 = time.time()
    prob_by_path = {}
    for i0 in range(0, len(needed), bs):
        chunk = needed[i0 : i0 + bs]
        imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in chunk]
        x = torch.from_numpy(np.stack([im.transpose(2, 0, 1) for im in imgs], axis=0)).float().div_(255.0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1 = torch.sigmoid(model(x)["logit_512"].float())[:, 0]
            p2 = torch.flip(torch.sigmoid(model(torch.flip(x, [-1]))["logit_512"].float()), [-1])[:, 0]
            pr = (0.5 * (p1 + p2)).cpu().numpy()
        for j, p in enumerate(chunk):
            prob_by_path[p] = (np.clip(pr[j], 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if (i0 + bs) % 320 == 0 or i0 + bs >= len(needed):
            print(f"  inferred {min(i0 + bs, len(needed))}/{len(needed)} ({time.time() - t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()

    pa = {r["id"]: prob_by_path[str(data_root / "A" / f"{r['id']}.png")] for r in rows}
    pb = {r["id"]: prob_by_path[str(data_root / "B" / f"{r['id']}.png")] for r in rows}
    return pa, pb


@torch.inference_mode()
def infer_dsalign_flows(rows: list[dict], data_root: Path, pack_dir: Path, sgac_ckpt: Path, device: torch.device, bs: int = 16) -> tuple[dict, dict]:
    """Extract learned DS-Align backward flows (2, 64, 64) and SGAC-Net predictions with 2-way flip TTA."""
    ds = WallSGACDataset(rows, None, {}, pack_dir, data_root, mode="test")
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    model = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).to(device)
    ck = torch.load(sgac_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=True)
    model.eval()

    flows, preds = {}, {}
    for batch in loader:
        def _g(k):
            return batch[k].to(device)

        def _hf(x):
            return torch.flip(x, dims=[-1])

        def _hfo(x):
            y = torch.flip(x, dims=[-1]).clone()
            y[:, 1] = -y[:, 1]
            return y

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(_g("sem_a"), _g("sem_b"), _g("f_a"), _g("f_b"), _g("wa"), _g("wb"), _g("oa"), _g("ob"), _g("ra"), _g("rb"))
            o2 = model(
                _hf(_g("sem_a")), _hf(_g("sem_b")), _hf(_g("f_a")), _hf(_g("f_b")),
                _hf(_g("wa")), _hf(_g("wb")), _hfo(_g("oa")), _hfo(_g("ob")), _hf(_g("ra")), _hf(_g("rb")),
            )
        fl1 = o1["flow_ba"].float()
        fl2 = torch.flip(o2["flow_ba"].float(), dims=[-1])
        fl2[:, 0] = -fl2[:, 0]
        fl = (0.5 * (fl1 + fl2)).cpu().numpy()

        pa = 0.5 * (torch.sigmoid(o1["logit_any"].float())[:, 0] + torch.flip(torch.sigmoid(o2["logit_any"].float()), [-1])[:, 0]).cpu().numpy()
        pe = 0.5 * (torch.sigmoid(o1["logit_early"].float())[:, 0] + torch.flip(torch.sigmoid(o2["logit_early"].float()), [-1])[:, 0]).cpu().numpy()
        pl = 0.5 * (torch.sigmoid(o1["logit_late"].float())[:, 0] + torch.flip(torch.sigmoid(o2["logit_late"].float()), [-1])[:, 0]).cpu().numpy()
        pep = 0.5 * (torch.sigmoid(o1["logit_ep"].float())[:, 0] + torch.flip(torch.sigmoid(o2["logit_ep"].float()), [-1])[:, 0]).cpu().numpy()
        pwin = 0.5 * ((1.0 - F.softmax(o1["scene_logit"].float(), dim=1)[:, 0]) + (1.0 - F.softmax(o2["scene_logit"].float(), dim=1)[:, 0])).cpu().numpy()

        for j, u in enumerate(batch["id"]):
            flows[u] = fl[j].astype(np.float32)
            preds[u] = {
                "p_any": pa[j].astype(np.float16),
                "p_early": pe[j].astype(np.float16),
                "p_late": pl[j].astype(np.float16),
                "p_ep": pep[j].astype(np.float16),
                "p_win": float(pwin[j]),
            }
    del model
    torch.cuda.empty_cache()
    return flows, preds


def load_romav2_flow(uid: str, align_dir: Path) -> np.ndarray:
    p = align_dir / f"{uid}.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing offline RoMa v2 flow file {p}. Run `python tools/align_romav2.py --split all --out_dir {align_dir}` first."
        )
    with np.load(p) as z:
        for k in ("flow_ba", "flow", "flow_64"):
            if k in z:
                fl = z[k].astype(np.float32)
                if fl.shape != (2, 64, 64):
                    return F.interpolate(torch.from_numpy(fl)[None], size=(64, 64), mode="bilinear", align_corners=False)[0].numpy()
                return fl
    return np.zeros((2, 64, 64), dtype=np.float32)


def load_gt_flow(uid: str, data_root: Path, is_test: bool) -> np.ndarray:
    p = (data_root / "sealed_test" / "aux" / f"{uid}.npz") if is_test else (data_root / "train_aux" / f"{uid}.npz")
    with np.load(p) as z:
        return z["flow_ba"].astype(np.float32)


def load_valid_mask(uid: str, side: str, data_root: Path) -> np.ndarray:
    p = data_root / f"valid_{side}" / f"{uid}.png"
    if p.exists():
        return np.asarray(Image.open(p)) > 127
    return np.ones((512, 512), dtype=bool)


def build_postclass_skels(
    rows: list[dict],
    data_root: Path,
    pa_u8: dict,
    pb_u8: dict,
    flows_64: dict | None,
    tau_w: float,
    r_cmp_m: float,
    min_cc_px: int,
    erode_border_px: int = 8,
    workers: int = 8,
) -> dict:
    """Compare aligned T1 and T2 single-date wall skeletons with physical-meter buffer r_cmp_m."""

    def _one(r):
        u = r["id"]
        dx, dy = float(r["dx"]), float(r["dy"])
        pa = pa_u8[u].astype(np.float32) / 255.0
        pb = pb_u8[u].astype(np.float32) / 255.0
        va = load_valid_mask(u, "A", data_root).astype(np.float32)
        vb = load_valid_mask(u, "B", data_root)

        if flows_64 is not None:
            fl = flows_64[u]
            pa_w = warp_map_512(pa, fl, is_mask=False)
            va_w = warp_map_512(va, fl, is_mask=True) > 0.5
            ones_in = warp_map_512(np.ones((512, 512), dtype=np.float32), fl, is_mask=False) > 0.99
            v_common = va_w & vb & ones_in
        else:
            pa_w = pa
            v_common = (va > 0.5) & vb

        if erode_border_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_border_px + 1, 2 * erode_border_px + 1))
            v_inner = cv2.erode(v_common.astype(np.uint8), k) > 0
        else:
            v_inner = v_common

        wa = (pa_w >= tau_w) & v_common
        wb = (pb >= tau_w) & v_common
        sa = skeletonize(wa) if wa.any() else np.zeros((512, 512), dtype=bool)
        sb = skeletonize(wb) if wb.any() else np.zeros((512, 512), dtype=bool)

        buf_b = phys_buffer(sb, dx, dy, r_cmp_m)
        buf_a = phys_buffer(sa, dx, dy, r_cmp_m)
        c_early = sa & (~buf_b) & v_inner
        c_late = sb & (~buf_a) & v_inner
        c_any = c_early | c_late

        if min_cc_px > 0 and c_any.any():
            nc, lb, st, _ = cv2.connectedComponentsWithStats(c_any.astype(np.uint8), connectivity=8)
            keep = st[:, cv2.CC_STAT_AREA] >= min_cc_px
            keep[0] = False
            c_any = keep[lb] if keep.any() else np.zeros_like(c_any)
        sk = skeletonize(c_any) if c_any.any() else np.zeros((512, 512), dtype=bool)
        return u, sk

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for u, sk in ex.map(_one, rows):
            out[u] = sk
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate post-classification extract-then-compare SGAC-Seg baselines.")
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--pack_dir", type=Path, default=PACK_DIR)
    ap.add_argument("--align_dir", type=Path, default=ALIGN_DIR)
    ap.add_argument("--seg_ckpt", type=Path, default=SEG_OUT_BASE / "sgac_seg_e2e" / "best.pt")
    ap.add_argument("--sgac_ckpt", type=Path, default=WALL_OUT_BASE / "sgac_single_best.pt")
    ap.add_argument("--sgac_report", type=Path, default=WALL_OUT_BASE / "sgac_single_report.json")
    ap.add_argument("--out_dir", type=Path, default=WALL_OUT_BASE / "postclass_sgac_seg")
    ap.add_argument("--regimes", nargs="+", choices=["raw", "romav2", "dsalign", "oracle_gt"], default=["raw", "romav2", "dsalign", "oracle_gt"])
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_rows = _load_jsonl(args.data_root / "samples_dev.jsonl")
    val_rows = [r for r in dev_rows if r.get("split") == "val"]
    test_rows = _load_jsonl(args.data_root / "sealed_test" / "sealed_manifest.jsonl")
    strata = build_wall_strata(test_rows)
    gt_cache = build_gt_cache(test_rows, args.data_root)
    boot_gt = preload_gt(test_rows, args.data_root)
    print(f"Loaded val={len(val_rows)}, sealed_test={len(test_rows)}", flush=True)

    pa_val, pb_val = infer_sgac_seg_probs(val_rows, args.data_root, args.seg_ckpt, device, bs=args.batch_size)
    pa_tst, pb_tst = infer_sgac_seg_probs(test_rows, args.data_root, args.seg_ckpt, device, bs=args.batch_size)

    need_sgac = ("dsalign" in args.regimes) or args.sgac_ckpt.exists()
    sgac_cnt = None
    sgac_topo = None
    fl_ds_val = fl_ds_tst = None
    if need_sgac and args.sgac_ckpt.exists() and args.sgac_report.exists():
        fl_ds_val, _ = infer_dsalign_flows(val_rows, args.data_root, args.pack_dir, args.sgac_ckpt, device, bs=args.batch_size)
        fl_ds_tst, sgac_preds_tst = infer_dsalign_flows(test_rows, args.data_root, args.pack_dir, args.sgac_ckpt, device, bs=args.batch_size)
        sgac_rep = json.loads(args.sgac_report.read_text("utf-8"))
        cfg = sgac_rep["locked_cfg"]
        sgac_skels_tst = decode_pred_dict(sgac_preds_tst, test_rows, cfg["tau_win"], cfg["tau_pix"], cfg["tau_chunk"])
        sgac_topo = eval_exact_topo(sgac_skels_tst, test_rows, gt_cache)
        sgac_cnt = pair_counts(sgac_skels_tst, test_rows, boot_gt)
        print(
            f"[Anchor SGAC-Net] CL_F1@5m={sgac_topo['clF1@5m']:.2f} CL_Q@5m={sgac_topo['clQ@5m']:.2f} "
            f"N_cc={sgac_topo['N_cc']} UT-FAR={sgac_topo['UT-FAR']:.2f}%",
            flush=True,
        )

    flow_regimes_val = {}
    flow_regimes_tst = {}
    for reg in args.regimes:
        if reg == "raw":
            flow_regimes_val[reg] = None
            flow_regimes_tst[reg] = None
        elif reg == "romav2":
            flow_regimes_val[reg] = {r["id"]: load_romav2_flow(r["id"], args.align_dir) for r in val_rows}
            flow_regimes_tst[reg] = {r["id"]: load_romav2_flow(r["id"], args.align_dir) for r in test_rows}
        elif reg == "dsalign":
            if fl_ds_val is None or fl_ds_tst is None:
                raise FileNotFoundError(f"Regime 'dsalign' requires --sgac_ckpt ({args.sgac_ckpt}) and --sgac_report ({args.sgac_report}).")
            flow_regimes_val[reg] = fl_ds_val
            flow_regimes_tst[reg] = fl_ds_tst
        elif reg == "oracle_gt":
            flow_regimes_val[reg] = {r["id"]: load_gt_flow(r["id"], args.data_root, is_test=False) for r in val_rows}
            flow_regimes_tst[reg] = {r["id"]: load_gt_flow(r["id"], args.data_root, is_test=True) for r in test_rows}

    report = {"sgac_full_anchor": sgac_topo, "regimes": {}}
    for reg in args.regimes:
        print(f"\n=== Post-Classification Regime: {reg} ===", flush=True)
        best_same_f1, best_same_mincc = -1.0, 20
        for min_cc in (10, 20, 35, 50, 75):
            sk_v = build_postclass_skels(val_rows, args.data_root, pa_val, pb_val, flow_regimes_val[reg], tau_w=0.50, r_cmp_m=5.0, min_cc_px=min_cc)
            f1v = float(evaluate_predictions(val_rows, sk_v, args.data_root, is_sealed=False, with_taxonomy=False)["at5m"]["F1"])
            if f1v > best_same_f1:
                best_same_f1, best_same_mincc = f1v, min_cc
        sk_t_same = build_postclass_skels(test_rows, args.data_root, pa_tst, pb_tst, flow_regimes_tst[reg], tau_w=0.50, r_cmp_m=5.0, min_cc_px=best_same_mincc)
        topo_same = eval_exact_topo(sk_t_same, test_rows, gt_cache)
        hr_same = eval_wall_strata(sk_t_same, test_rows, strata, args.data_root)
        boot_same = paired_bootstrap(sgac_cnt, pair_counts(sk_t_same, test_rows, boot_gt)) if sgac_cnt is not None else None

        best_val_f1, best_cfg = -1.0, (0.50, 5.0, 20)
        for tau_w in (0.40, 0.50, 0.60, 0.70):
            for r_cmp in (3.0, 5.0, 7.0, 9.0):
                for min_cc in (20, 40, 70):
                    sk_v = build_postclass_skels(val_rows, args.data_root, pa_val, pb_val, flow_regimes_val[reg], tau_w=tau_w, r_cmp_m=r_cmp, min_cc_px=min_cc)
                    f1v = float(evaluate_predictions(val_rows, sk_v, args.data_root, is_sealed=False, with_taxonomy=False)["at5m"]["F1"])
                    if f1v > best_val_f1:
                        best_val_f1, best_cfg = f1v, (tau_w, r_cmp, min_cc)
        sk_t_opt = build_postclass_skels(test_rows, args.data_root, pa_tst, pb_tst, flow_regimes_tst[reg], tau_w=best_cfg[0], r_cmp_m=best_cfg[1], min_cc_px=best_cfg[2])
        topo_opt = eval_exact_topo(sk_t_opt, test_rows, gt_cache)
        hr_opt = eval_wall_strata(sk_t_opt, test_rows, strata, args.data_root)
        boot_opt = paired_bootstrap(sgac_cnt, pair_counts(sk_t_opt, test_rows, boot_gt)) if sgac_cnt is not None else None

        print(
            f"  [Same-tol r=5m, min_cc={best_same_mincc}] CL_F1@5m={topo_same['clF1@5m']:.2f}% UT-FAR={topo_same['UT-FAR']:.2f}% | "
            f"[Val-tuned tau={best_cfg[0]}, r={best_cfg[1]}m, min_cc={best_cfg[2]}] CL_F1@5m={topo_opt['clF1@5m']:.2f}% UT-FAR={topo_opt['UT-FAR']:.2f}%",
            flush=True,
        )
        report["regimes"][reg] = {
            "same_tol_5m": {
                "tau_w": 0.50, "r_cmp_m": 5.0, "min_cc_px": best_same_mincc, "val_clF1_5m": round(best_same_f1, 2),
                "test_topo": topo_same, "hard_regimes": hr_same, "bootstrap_vs_full": boot_same,
            },
            "val_tuned": {
                "tau_w": best_cfg[0], "r_cmp_m": best_cfg[1], "min_cc_px": best_cfg[2], "val_clF1_5m": round(best_val_f1, 2),
                "test_topo": topo_opt, "hard_regimes": hr_opt, "bootstrap_vs_full": boot_opt,
            },
        }

    out_p = args.out_dir / "postclass_sgac_seg_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved post-classification report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
