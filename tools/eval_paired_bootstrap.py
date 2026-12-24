"""Exact B=10,000 Paired Bootstrap Significance Evaluator on WallUnalignedCD (659 sealed pairs).

Computes exact per-pair meter counts `[p5_hit, p5_tot, r5_hit, r5_tot]` matching
`sgac_net/utils/eval_metrics.py` bit-for-bit, and evaluates 95% confidence intervals and
two-sided p-values for `CL_F1@5m(A) - CL_F1@5m(B)` over any two models (SGAC-Net checkpoints,
same-backbone control checkpoints, or pre-exported `.npz` binary skeleton dictionaries).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.sgac_net import SGACNet  # noqa: E402
from train_dinov3_control import (  # noqa: E402
    ALIGN_DIR,
    ControlDataset,
    DINOv3SiamUNet,
)
from train_wall import (  # noqa: E402
    DATA_ROOT,
    PACK_DIR,
    WallSGACDataset,
    _load_jsonl,
    decode_pred_dict,
    evaluate_align_and_preds,
)


def preload_gt(test_rows: list[dict], data_root: Path) -> dict:
    """Preload ground-truth skeletons and distance transforms for WallUnalignedCD sealed_test."""
    lbl_dir = data_root / "sealed_test" / "labels"

    def _one(r):
        uid = r["id"]
        dx, dy = float(r["dx"]), float(r["dy"])
        px_m = 0.5 * (dx + dy)
        ev = np.asarray(Image.open(lbl_dir / f"{uid}.png"))
        valid = ev != 255
        gt = ev == 1
        d_gt = distance_transform_edt(~gt, sampling=(dy, dx)).astype(np.float32) if gt.any() else None
        g_m = float(gt.sum()) * px_m
        return uid, (dx, dy, px_m, valid, gt, d_gt, g_m)

    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(_one, test_rows))


def pair_counts(skels: dict, test_rows: list[dict], gt_cache: dict) -> np.ndarray:
    """Exact per-pair `[p5_hit, p5_tot, r5_hit, r5_tot]` meter totals matching `eval_metrics.py`."""

    def _one(r):
        uid = r["id"]
        dx, dy, px_m, valid, gt, d_gt, g_m = gt_cache[uid]
        pred = skels.get(uid, None)
        if pred is None:
            return (0.0, 0.0, 0.0, g_m)
        pred_v = pred.astype(bool) & valid
        p_m = float(pred_v.sum()) * px_m
        p5_h = float((d_gt[pred_v] <= 5.0).sum()) * px_m if (pred_v.any() and d_gt is not None) else 0.0
        if gt.any() and pred_v.any():
            d_pr = distance_transform_edt(~pred_v, sampling=(dy, dx))
            r5_h = float((d_pr[gt] <= 5.0).sum()) * px_m
        else:
            r5_h = 0.0
        return (p5_h, p_m, r5_h, g_m)

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_one, test_rows))
    return np.asarray(rows, dtype=np.float64)


def paired_bootstrap(cnt_a: np.ndarray, cnt_b: np.ndarray, n_boot: int = 10000, seed: int = 20261129) -> dict:
    """Exact paired bootstrap for delta = CL_F1@5m(A) - CL_F1@5m(B) across paired test tiles."""

    def _f1(c):
        p = c[..., 0] / np.maximum(c[..., 1], 1e-8)
        r = c[..., 2] / np.maximum(c[..., 3], 1e-8)
        return 200.0 * p * r / np.maximum(p + r, 1e-12)

    f1_a = float(_f1(cnt_a.sum(axis=0)))
    f1_b = float(_f1(cnt_b.sum(axis=0)))
    obs = f1_a - f1_b
    rng = np.random.RandomState(seed)
    n = cnt_a.shape[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        e = min(n_boot, s + 1000)
        idx = rng.randint(0, n, size=(e - s, n))
        diffs[s:e] = _f1(cnt_a[idx].sum(axis=1)) - _f1(cnt_b[idx].sum(axis=1))
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    p_le = float((np.sum(diffs <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(diffs >= 0.0) + 1) / (n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_pairs": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "f1_a": round(f1_a, 2),
        "f1_b": round(f1_b, 2),
        "delta": round(obs, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "p_two_sided": round(p_two, 6),
        "p_str": "<0.0001" if p_two < 0.0001 else f"{p_two:.4f}",
    }


@torch.inference_mode()
def load_sgac_skels(ckpt_path: Path, rep_path: Path, test_rows: list[dict], data_root: Path, pack_dir: Path) -> dict:
    """Reproduce exact SGAC-Net sealed-test skeleton predictions from saved checkpoint and report."""
    rep = json.loads(rep_path.read_text("utf-8"))
    cfg = rep["locked_cfg"]
    ds = WallSGACDataset(test_rows, None, {}, pack_dir, data_root, mode="test")
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    model = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).cuda()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=True)
    model.eval()
    preds, _ = evaluate_align_and_preds(model, loader, test_rows, is_val=False, use_tta=True)
    return decode_pred_dict(preds, test_rows, cfg["tau_win"], cfg["tau_pix"], cfg["tau_chunk"])


@torch.inference_mode()
def load_ctrl_skels(ckpt_path: Path, rep_path: Path, test_rows: list[dict], use_romav2: bool, pack_dir: Path, align_dir: Path) -> dict:
    """Reproduce exact DINOv3/ResNet-50 SiamUNet control skeleton predictions."""
    rep = json.loads(rep_path.read_text("utf-8"))
    thr = float(rep["thr"])
    min_area_128 = int(rep.get("min_area_128", 16))
    ds = ControlDataset(test_rows, None, {}, pack_dir, align_dir, use_romav2=use_romav2, mode="test")
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    model = DINOv3SiamUNet(sem_dim=128, f_dim=64).cuda()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=True)
    model.eval()
    pmap = {}
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(
                b["sem_a"].cuda(), b["sem_b"].cuda(), b["f_a"].cuda(), b["f_b"].cuda(),
                b["ra"].cuda(), b["rb"].cuda(), b["fl"].cuda() if use_romav2 else None,
            )
        pr = torch.sigmoid(lg.float())[:, 0].cpu().numpy()
        for j, u in enumerate(b["id"]):
            pmap[u] = pr[j]

    def _one(kv):
        u, p = kv
        m = p >= thr
        if not m.any():
            return u, np.zeros((512, 512), dtype=bool)
        if min_area_128 > 0:
            nc, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            keep = st[:, cv2.CC_STAT_AREA] >= min_area_128
            keep[0] = False
            if not keep.any():
                return u, np.zeros((512, 512), dtype=bool)
            m = keep[lbl]
        up = cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
        return u, skeletonize(up)

    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(_one, pmap.items()))


def load_skels_by_spec(kind: str, ckpt: Path | None, rep: Path | None, skel_npz: Path | None, test_rows: list[dict], data_root: Path, pack_dir: Path, align_dir: Path) -> dict:
    if kind == "skel_npz":
        if skel_npz is None:
            raise ValueError("kind='skel_npz' requires --skel_a / --skel_b path to a .npz archive of boolean 512x512 masks.")
        with np.load(skel_npz, allow_pickle=False) as z:
            if "ids" in z.files and "skels" in z.files:
                ids = [str(u) for u in z["ids"]]
                sk = z["skels"]
                return {u: sk[i].astype(bool) for i, u in enumerate(ids)}
            return {k: z[k].astype(bool) for k in z.files}
    if ckpt is None or rep is None:
        raise ValueError(f"kind='{kind}' requires both checkpoint and report JSON paths.")
    if kind == "sgac":
        return load_sgac_skels(ckpt, rep, test_rows, data_root, pack_dir)
    if kind == "ctrl_raw":
        return load_ctrl_skels(ckpt, rep, test_rows, False, pack_dir, align_dir)
    if kind == "ctrl_romav2":
        return load_ctrl_skels(ckpt, rep, test_rows, True, pack_dir, align_dir)
    raise ValueError(f"Unknown model kind: {kind}")


def main():
    ap = argparse.ArgumentParser(description="Run exact B=10,000 paired bootstrap between two models on WallUnalignedCD sealed_test.")
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--align_dir", type=Path, default=ALIGN_DIR)
    ap.add_argument("--type_a", choices=["sgac", "ctrl_raw", "ctrl_romav2", "skel_npz"], required=True)
    ap.add_argument("--ckpt_a", type=Path, default=None)
    ap.add_argument("--report_a", type=Path, default=None)
    ap.add_argument("--pack_a", type=Path, default=PACK_DIR)
    ap.add_argument("--skel_a", type=Path, default=None)
    ap.add_argument("--type_b", choices=["sgac", "ctrl_raw", "ctrl_romav2", "skel_npz"], required=True)
    ap.add_argument("--ckpt_b", type=Path, default=None)
    ap.add_argument("--report_b", type=Path, default=None)
    ap.add_argument("--pack_b", type=Path, default=PACK_DIR)
    ap.add_argument("--skel_b", type=Path, default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    test_rows = _load_jsonl(args.data_root / "sealed_test" / "sealed_manifest.jsonl")
    gt_cache = preload_gt(test_rows, args.data_root)
    sk_a = load_skels_by_spec(args.type_a, args.ckpt_a, args.report_a, args.skel_a, test_rows, args.data_root, args.pack_a, args.align_dir)
    sk_b = load_skels_by_spec(args.type_b, args.ckpt_b, args.report_b, args.skel_b, test_rows, args.data_root, args.pack_b, args.align_dir)

    cnt_a = pair_counts(sk_a, test_rows, gt_cache)
    cnt_b = pair_counts(sk_b, test_rows, gt_cache)
    res = paired_bootstrap(cnt_a, cnt_b, n_boot=args.n_boot, seed=args.seed)
    print(
        f"[PAIRED BOOTSTRAP B={args.n_boot} on {res['n_pairs']} sealed pairs] "
        f"A={res['f1_a']:.2f}% vs B={res['f1_b']:.2f}% | delta={res['delta']:+.2f} pp | "
        f"95% CI [{res['ci95'][0]:+.2f}, {res['ci95'][1]:+.2f}] | p={res['p_str']}",
        flush=True,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
