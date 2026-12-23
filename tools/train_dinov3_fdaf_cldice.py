"""Same-Backbone Strong Baselines on Frozen DINOv3 SAT-493M (WallUnalignedCD):
  1. `DINOv3-FDAF`                  : Spatial/Channel Exchange + multi-scale Flow Dual-Alignment Fusion (FDAF).
  2. `DINOv3-SiamUNet + clDice`     : Raw DINOv3-SiamUNet with differentiable Soft-clDice topology loss.
  3. `RoMa v2 + DINOv3-SiamUNet + clDice`: Offline RoMa v2 pre-registration + Soft-clDice loss.

Uses the exact same Stage-1 DINOv3 SAT-493M feature pack, 25-epoch schedule, validation-core
threshold selection, and 659-pair sealed-test evaluation as `tools/train_dinov3_control.py`.
"""
from __future__ import annotations

import argparse
import json
import random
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_train_targets import build_128_targets  # noqa: E402
from sgac_net.models.sgac_net import ConvGN, ResGN  # noqa: E402
from sgac_net.models.sota_models import _ChannelExchange, _FDAF, _SpatialExchange  # noqa: E402
from sgac_net.utils.eval_metrics import evaluate_predictions  # noqa: E402
from train_dinov3_control import (  # noqa: E402
    ALIGN_DIR,
    DATA_ROOT,
    OUT_BASE,
    PACK_DIR,
    TARGET_CACHE,
    ControlDataset,
    DINOv3SiamUNet,
    _load_jsonl,
    _load_list,
)


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. DINOv3-FDAF (Spatial/Channel Exchange + Multi-Scale FDAF on DINOv3)
# ==============================================================================
class DINOv3FDAF(nn.Module):
    """Frozen DINOv3 SAT-493M UNet upgraded with Spatial/Channel Exchange and 3-scale FDAF."""

    def __init__(self, sem_dim: int = 128, f_dim: int = 64):
        super().__init__()
        self.enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
        self.enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
        self.enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))

        self.ex64 = _SpatialExchange(0.5)
        self.ex32 = _ChannelExchange(0.5)

        self.fdaf32 = _FDAF(160)
        self.fdaf64 = _FDAF(96)
        self.fdaf128 = _FDAF(64)

        self.bot = nn.Sequential(ConvGN(160 * 2, 160, 3, 1), ResGN(160))
        self.dec64 = nn.Sequential(ConvGN(160 + 96 * 2, 96, 3, 1), ResGN(96))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 2, 64, 3, 1), ResGN(64))
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, sem_a, sem_b, f_a, f_b, rgb_a, rgb_b, flow_ba=None):
        ra = F.avg_pool2d(rgb_a, 2)
        rb = F.avg_pool2d(rgb_b, 2)

        e128_a = self.enc128(torch.cat([f_a, ra], dim=1))
        e128_b = self.enc128(torch.cat([f_b, rb], dim=1))

        e64_a = self.enc64(e128_a)
        e64_b = self.enc64(e128_b)
        e64_a_ex, e64_b_ex = self.ex64(e64_a, e64_b)

        e32_a = self.enc32(
            torch.cat([e64_a_ex, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], dim=1)
        )
        e32_b = self.enc32(
            torch.cat([e64_b_ex, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], dim=1)
        )
        e32_a_ex, e32_b_ex = self.ex32(e32_a, e32_b)

        f32 = self.fdaf32(e32_a_ex, e32_b_ex)
        f64 = self.fdaf64(e64_a, e64_b)
        f128 = self.fdaf128(e128_a, e128_b)

        b32 = self.bot(f32)
        d64 = self.dec64(torch.cat([F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), f64], dim=1))
        d128 = self.dec128(torch.cat([F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), f128], dim=1))
        return self.head(d128)


# ==============================================================================
# 2. Differentiable Soft-clDice Loss (Shit et al., CVPR 2021)
# ==============================================================================
def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(
    prob: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, iters: int = 3, smooth: float = 1.0
) -> torch.Tensor:
    p = prob * valid
    t = target * valid
    skel_p = _soft_skel(p, iters)
    skel_t = _soft_skel(t, iters)
    tprec = ((skel_p * t).sum() + smooth) / (skel_p.sum() + smooth)
    tsens = ((skel_t * p).sum() + smooth) / (skel_t.sum() + smooth)
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-6)
    return 1.0 - cl_dice


# ==============================================================================
# 3. Exact WallUnalignedCD Topological & Physical-Stratum Evaluators
# ==============================================================================
def build_gt_cache(test_rows: list[dict], data_root: Path) -> dict:
    lbl_dir = data_root / "sealed_test" / "labels"
    cache = {}
    for r in test_rows:
        uid = r["id"]
        dx, dy = float(r["dx"]), float(r["dy"])
        px_m = 0.5 * (dx + dy)
        ev = np.asarray(Image.open(lbl_dir / f"{uid}.png"))
        valid = ev != 255
        gt = ev == 1
        d_gt = distance_transform_edt(~gt, sampling=(dy, dx)) if gt.any() else None
        cache[uid] = (dx, dy, px_m, valid, gt, d_gt, bool(r["is_changed"]))
    return cache


def eval_exact_topo(mask_dict: dict, test_rows: list[dict], gt_cache: dict) -> dict:
    def _one(r):
        uid = r["id"]
        dx, dy, px_m, valid, gt, d_gt, is_chg = gt_cache[uid]
        m = mask_dict.get(uid, None)
        if m is None:
            m = np.zeros((512, 512), dtype=bool)
        else:
            m = m.astype(bool) & valid
        n_cc = 0
        l_max = 0
        if m.any():
            num, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            n_cc = num - 1
            if num > 1:
                l_max = int(stats[1:, cv2.CC_STAT_AREA].max())
        p_m = float(m.sum()) * px_m
        g_m = float(gt.sum()) * px_m
        fa_cnt = 1 if ((not is_chg) and p_m > 0) else 0
        fa_len = p_m if ((not is_chg) and p_m > 0) else 0.0
        p5 = p2 = r5 = r2 = 0.0
        if m.any() and gt.any():
            d_pr = distance_transform_edt(~m, sampling=(dy, dx))
            p5 = float((d_gt[m] <= 5.0).sum()) * px_m
            p2 = float((d_gt[m] <= 2.0).sum()) * px_m
            r5 = float((d_pr[gt] <= 5.0).sum()) * px_m
            r2 = float((d_pr[gt] <= 2.0).sum()) * px_m
        return (n_cc, l_max, p_m, g_m, p5, r5, p2, r2, fa_cnt, fa_len, 0 if is_chg else 1)

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_one, test_rows))
    n_cc = sum(x[0] for x in rows)
    l_max = max(x[1] for x in rows)
    p_m = sum(x[2] for x in rows)
    g_m = sum(x[3] for x in rows)
    p5 = sum(x[4] for x in rows)
    r5 = sum(x[5] for x in rows)
    p2 = sum(x[6] for x in rows)
    r2 = sum(x[7] for x in rows)
    fa_cnt = sum(x[8] for x in rows)
    fa_len = sum(x[9] for x in rows)
    n_neg = sum(x[10] for x in rows)

    cl_p5 = 100.0 * p5 / max(p_m, 1e-6)
    cl_r5 = 100.0 * r5 / max(g_m, 1e-6)
    cl_f1_5 = 2.0 * cl_p5 * cl_r5 / max(cl_p5 + cl_r5, 1e-6)
    cl_q_5 = 100.0 * p5 / max(p_m + g_m - r5, 1e-6)
    cl_p2 = 100.0 * p2 / max(p_m, 1e-6)
    cl_r2 = 100.0 * r2 / max(g_m, 1e-6)
    cl_f1_2 = 2.0 * cl_p2 * cl_r2 / max(cl_p2 + cl_r2, 1e-6)
    utfar = 100.0 * fa_cnt / max(n_neg, 1)
    return {
        "clP@5m": round(cl_p5, 2),
        "clR@5m": round(cl_r5, 2),
        "clF1@5m": round(cl_f1_5, 2),
        "clQ@5m": round(cl_q_5, 2),
        "clF1@2m": round(cl_f1_2, 2),
        "N_cc": int(n_cc),
        "L_max": int(l_max),
        "FA": int(fa_cnt),
        "UT-FAR": round(utfar, 2),
        "FA_len": round(fa_len, 1),
    }


def build_wall_strata(test_rows: list[dict]) -> dict[str, list[str]]:
    """Build 659-pair physical-regime strata using anonymized `region_group` (or `box` fallback)."""
    all_ids = [r["id"] for r in test_rows]

    def _is_cross_season(r):
        da, db = r.get("date_A", ""), r.get("date_B", "")
        if len(da) >= 7 and len(db) >= 7:
            ma, mb = int(da[5:7]), int(db[5:7])
            dm = min(abs(ma - mb), 12 - abs(ma - mb))
            return dm >= 3
        return int(r.get("d_month", 0)) >= 3

    def _is_west(r):
        if "region_group" in r:
            return str(r["region_group"]).lower() == "west"
        if "box" in r:
            return float(r["box"][0]) < 116.0
        return False

    return {
        "all_659": all_ids,
        "same_season": [r["id"] for r in test_rows if not _is_cross_season(r)],
        "cross_season": [r["id"] for r in test_rows if _is_cross_season(r)],
        "west_earthen": [r["id"] for r in test_rows if _is_west(r)],
        "east_brick": [r["id"] for r in test_rows if not _is_west(r)],
        "shift_le5m": [r["id"] for r in test_rows if float(r.get("native_shift_med_m", 0.0)) <= 5.0],
        "shift_gt5m": [r["id"] for r in test_rows if float(r.get("native_shift_med_m", 0.0)) > 5.0],
    }


def eval_wall_strata(skels: dict, test_rows: list[dict], strata: dict[str, list[str]], data_root: Path) -> dict:
    out = {}
    m_all = evaluate_predictions(test_rows, skels, data_root, is_sealed=True, subset_ids=strata["all_659"], with_taxonomy=False)
    out["all_clF1_5m"] = round(float(m_all["at5m"]["F1"]), 2)
    out["all_clF1_2m"] = round(float(m_all["at2m"]["F1"]), 2)
    out["all_FA"] = int(m_all["stable_alarms"]["count"])
    out["dir1_disappear"] = round(float(m_all["by_direction_5m"]["1"]["F1"]), 2)
    out["dir2_restore"] = round(float(m_all["by_direction_5m"]["2"]["F1"]), 2)
    out["micro_lt20m"] = round(float(m_all["by_length_5m"]["short_<20m"]["F1"]), 2)
    for k in ("same_season", "cross_season", "west_earthen", "east_brick", "shift_le5m", "shift_gt5m"):
        if not strata[k]:
            continue
        mk = evaluate_predictions(test_rows, skels, data_root, is_sealed=True, subset_ids=strata[k], with_taxonomy=False)
        out[k] = round(float(mk["at5m"]["F1"]), 2)
        out[f"{k}_FA"] = int(mk["stable_alarms"]["count"])
    return out


def run_one(tag: str, model_cls, use_romav2: bool, use_cldice: bool, dev_rows, test_rows, targets, id2t, gt_cache, strata, args):
    rep_path = args.out_dir / f"{tag}_report.json"
    if rep_path.exists() and not args.overwrite:
        print(f"[{tag}] Already completed -> skipping (pass --overwrite to rerun)", flush=True)
        return json.loads(rep_path.read_text("utf-8"))

    seed_all(args.seed)
    train_ids = set(_load_list(args.data_root / "list" / "full_train.txt"))
    val_core_ids = _load_list(args.data_root / "list" / "core_val.txt")
    val_full_ids = _load_list(args.data_root / "list" / "full_val.txt")
    test_full_ids = _load_list(args.data_root / "list" / "full_test.txt")

    train_rows = [r for r in dev_rows if r["id"] in train_ids]
    val_core_rows = [r for r in dev_rows if r["id"] in set(val_core_ids)]
    val_full_rows = [r for r in dev_rows if r["id"] in set(val_full_ids)]

    tr_ds = ControlDataset(train_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "train")
    vc_ds = ControlDataset(val_core_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "val")
    vf_ds = ControlDataset(val_full_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "val")
    te_ds = ControlDataset(test_rows, None, {}, args.pack_dir, args.align_dir, use_romav2, "test")

    tr_l = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    vc_l = DataLoader(vc_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    vf_l = DataLoader(vf_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_l = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = model_cls(sem_dim=128, f_dim=64).cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_l), eta_min=1e-6)
    print(f"\n[{tag}] params={n_params:.2f}M | romav2={use_romav2} | cldice={use_cldice} | epochs={args.epochs}", flush=True)

    @torch.inference_mode()
    def _predict(loader):
        model.eval()
        out_p = {}
        for b in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(
                    b["sem_a"].cuda(), b["sem_b"].cuda(), b["f_a"].cuda(), b["f_b"].cuda(),
                    b["ra"].cuda(), b["rb"].cuda(), b["fl"].cuda() if use_romav2 else None,
                )
            pr = torch.sigmoid(lg.float())[:, 0].cpu().numpy()
            for j, u in enumerate(b["id"]):
                out_p[u] = pr[j]
        return out_p

    def _to_skels(pmap, thr, min_area=16):
        def _one(kv):
            u, p = kv
            m = p >= thr
            if not m.any():
                return u, np.zeros((512, 512), dtype=bool)
            if min_area > 0:
                nc, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
                keep = st[:, cv2.CC_STAT_AREA] >= min_area
                keep[0] = False
                if not keep.any():
                    return u, np.zeros((512, 512), dtype=bool)
                m = keep[lbl]
            up = cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            return u, skeletonize(up)

        with ThreadPoolExecutor(max_workers=8) as ex:
            return dict(ex.map(_one, pmap.items()))

    best_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for b in tr_l:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(
                    b["sem_a"].cuda(), b["sem_b"].cuda(), b["f_a"].cuda(), b["f_b"].cuda(),
                    b["ra"].cuda(), b["rb"].cuda(), b["fl"].cuda() if use_romav2 else None,
                )
            t = b["ta"].cuda().float()
            v = b["vl"].cuda().float()
            w = v * (1.0 + 14.0 * t)
            bce = (F.binary_cross_entropy_with_logits(lg.float(), t, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
            p = torch.sigmoid(lg.float()) * v
            dice = 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
            if use_cldice:
                cl = soft_cldice_loss(torch.sigmoid(lg.float()), t, v, iters=3)
                loss = bce + 0.7 * dice + 0.3 * cl
            else:
                loss = bce + dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        if (ep + 1) in (5, 10, 15, 20, args.epochs):
            pv = _predict(vc_l)
            sk = _to_skels(pv, 0.55, 16)
            m = evaluate_predictions(val_core_rows, sk, args.data_root, is_sealed=False, with_taxonomy=False)
            f1 = m["at5m"]["F1"]
            if f1 > best_f1:
                best_f1, best_ep = f1, ep + 1
                torch.save(model.state_dict(), args.out_dir / f"{tag}_best.pt")
            print(
                f"[{tag}] Ep {ep+1:02d}/{args.epochs} ({time.time()-t0:4.0f}s) | "
                f"VAL_c P={m['at5m']['P']:.2f}% R={m['at5m']['R']:.2f}% F1={f1:.2f}% "
                f"alm={m['stable_alarms']['count']}/{m['n_neg']}",
                flush=True,
            )

    model.load_state_dict(torch.load(args.out_dir / f"{tag}_best.pt", map_location="cpu", weights_only=False))
    pv = _predict(vf_l)
    pt = _predict(te_l)

    best_thr, best_ma, best_vf1 = 0.5, 16, -1.0
    for thr in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90):
        for ma in (0, 16):
            sk = _to_skels({u: pv[u] for u in val_core_ids}, thr, ma)
            f1 = evaluate_predictions(val_core_rows, sk, args.data_root, is_sealed=False, with_taxonomy=False)["at5m"]["F1"]
            if f1 > best_vf1:
                best_vf1, best_thr, best_ma = f1, thr, ma

    sk_v = _to_skels(pv, best_thr, best_ma)
    sk_t = _to_skels(pt, best_thr, best_ma)
    topo = eval_exact_topo(sk_t, test_rows, gt_cache)
    hard = eval_wall_strata(sk_t, test_rows, strata, args.data_root)

    rep = {
        "model": tag,
        "params_M": round(n_params, 2),
        "seed": args.seed,
        "best_epoch": best_ep,
        "thr": best_thr,
        "min_area_128": best_ma,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "test_topo": topo,
        "hard_regimes": hard,
        "val_core": evaluate_predictions(val_full_rows, sk_v, args.data_root, is_sealed=False, subset_ids=val_core_ids, with_taxonomy=True),
        "test_full": evaluate_predictions(test_rows, sk_t, args.data_root, is_sealed=True, subset_ids=test_full_ids, with_taxonomy=False),
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"[{tag}] FINAL (thr={best_thr}, ma={best_ma}) | F1@5m={topo['clF1@5m']:.2f}% "
        f"(Corr={topo['clP@5m']:.2f} Comp={topo['clR@5m']:.2f}) CL_Q={topo['clQ@5m']:.2f}% "
        f"F1@2m={topo['clF1@2m']:.2f}% Ncc={topo['N_cc']} UT-FAR={topo['UT-FAR']:.2f}% "
        f"({topo['FA']}/383, {topo['FA_len']}m)",
        flush=True,
    )
    return rep


def main():
    ap = argparse.ArgumentParser(description="Train DINOv3-FDAF and Soft-clDice strong baselines on WallUnalignedCD.")
    ap.add_argument("--models", choices=["fdaf", "cldice_raw", "cldice_romav2", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--pack_dir", type=Path, default=PACK_DIR)
    ap.add_argument("--align_dir", type=Path, default=ALIGN_DIR)
    ap.add_argument("--target_cache", type=Path, default=TARGET_CACHE)
    ap.add_argument("--out_dir", type=Path, default=OUT_BASE / "dinov3_strong_baselines")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = _load_jsonl(args.data_root / "samples_dev.jsonl")
    test_rows = _load_jsonl(args.data_root / "sealed_test" / "sealed_manifest.jsonl")
    targets = build_128_targets(args.data_root, dev_rows, args.target_cache)
    id2t = {str(u): i for i, u in enumerate(targets["ids"])}
    gt_cache = build_gt_cache(test_rows, args.data_root)
    strata = build_wall_strata(test_rows)

    specs = {
        "fdaf": ("dinov3_fdaf_raw", DINOv3FDAF, False, False),
        "cldice_raw": ("dinov3_siamunet_cldice_raw", DINOv3SiamUNet, False, True),
        "cldice_romav2": ("dinov3_siamunet_cldice_romav2", DINOv3SiamUNet, True, True),
    }
    keys = ["fdaf", "cldice_raw", "cldice_romav2"] if args.models == "all" else [args.models]
    for k in keys:
        tag, cls, use_roma, use_cl = specs[k]
        run_one(tag, cls, use_roma, use_cl, dev_rows, test_rows, targets, id2t, gt_cache, strata, args)


if __name__ == "__main__":
    main()
