"""Top-Journal Comprehensive Module Ablation Runner for SGAC-Net on WallUnalignedCD & WRCD-Unaligned.

Covers 4 clean orthogonal ablation sections (100% identical splits, seeds, optimizer, and official metrics):
  Section 1 (Macro Synergy):   wo_dsalign, wo_damatch (DS-Align + Plain SiamUNet), wo_struct_ori
  Section 2 (DS-Align):        ds_stage_a (Affine-IRLS only), ds_stage_ab (w/o Stage C 64x64 fine corr),
                               ds_wo_cyc_irls (uniform 1-step affine), ds_wo_vol_ce (w/o corr-vol Soft-CE)
  Section 3 (DA-Match):        da_wo_localmatch, da_wo_null, da_wo_cross32, da_wo_dirasym, da_wo_rad_film
  Section 4 (Sensitivity/TAS): sens_r1 (r=1), sens_r3 (r=3), plus instant zero-retraining TAS-Decode breakdown on Wall!
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.sgac_net import SGACNet, corr_volume_bilinear_ce  # noqa: E402
from train_wall import (  # noqa: E402
    DATA_ROOT as WALL_ROOT,
    PACK_DIR as WALL_PACK,
    TARGET_CACHE as WALL_TCACHE,
    OUT_BASE as WALL_OUT,
    WallSGACDataset,
    apply_online_synthetic_shift_to_a,
    _weighted_bce_dice,
    evaluate_align_and_preds,
    decode_pred_dict,
    _load_jsonl,
    _load_list,
)
from train_wrcd import (  # noqa: E402
    WRCD_DIR,
    OUT_BASE as WRCD_OUT,
    WRCDPairDataset,
    eval_wrcd_metrics,
    _bce_dice as wrcd_bce_dice,
)
from sgac_net.utils.eval_metrics import evaluate_predictions  # noqa: E402


ABLATION_SPECS = {
    # Section 1: Macro Synergy
    "wo_dsalign": {
        "model_kw": {"use_aligner": False},
        "loss_kw": {"use_vol_ce": False, "use_dir_loss": True, "plain_loss": False},
        "desc": "w/o DS-Align (Bidirectional DA-Match only)",
    },
    "wo_damatch": {
        "model_kw": {"use_aligner": True, "plain_decoder": True},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": False, "plain_loss": True},
        "desc": "w/o DA-Match (DS-Align + Plain SiamUNet decoder)",
    },
    "wo_struct_ori": {
        "model_kw": {"use_aligner": True, "use_struct_guide": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "w/o Structure & Orientation Guidance (sem+f+rgb only)",
    },
    "m3c_ori_wrapped": {
        "model_kw": {"use_aligner": True, "ori_mode": "wrapped_angle"},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "Scalar wrapped angle theta/pi (replacing continuous double-angle tangent)",
    },
    # Section 2: DS-Align Internal Mechanics
    "ds_stage_a": {
        "model_kw": {"use_aligner": True, "align_stage": "a"},
        "loss_kw": {"use_vol_ce": True, "use_vol64": False, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align Stage A only (Affine-IRLS, w/o Stage B Persp & Stage C Fine)",
    },
    "ds_stage_ab": {
        "model_kw": {"use_aligner": True, "align_stage": "ab"},
        "loss_kw": {"use_vol_ce": True, "use_vol64": False, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align Stage A+B only (Affine+8DOF Persp, w/o Stage C 64x64 Fine Corr)",
    },
    "ds_wo_cyc_irls": {
        "model_kw": {"use_aligner": True, "use_cyc_irls": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align w/o Cycle-Consistency & 2-Step Cauchy-IRLS",
    },
    "ds_wo_vol_ce": {
        "model_kw": {"use_aligner": True},
        "loss_kw": {"use_vol_ce": False, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align w/o Correlation-Volume Soft-Bilinear CE Supervision",
    },
    # Section 3: Bidirectional DA-Match Internal Mechanics
    "da_wo_localmatch": {
        "model_kw": {"use_aligner": True, "use_local_match": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o Multi-Scale LocalMatchBlock",
    },
    "da_wo_null": {
        "model_kw": {"use_aligner": True, "use_null_state": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o Explicit Null-Unmatched State",
    },
    "da_wo_cross32": {
        "model_kw": {"use_aligner": True, "use_cross_attn": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o 32x32 BiTemporalCrossBlock",
    },
    "da_wo_dirasym": {
        "model_kw": {"use_aligner": True, "use_dir_asym": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": False, "plain_loss": False},
        "desc": "DA-Match w/o Direction-Asymmetric Decoupling (single binary head)",
    },
    "da_wo_rad_film": {
        "model_kw": {"use_aligner": True, "use_rad_film": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o Flank Radiometric Contrast & Scene FiLM",
    },
    "ds_stage_ac": {
        "model_kw": {"use_aligner": True, "align_stage": "ac"},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align Stage A+C only (w/o Stage B 8-DOF Homography)",
    },
    "da_wo_rad_only": {
        "model_kw": {"use_aligner": True, "use_rad": False, "use_film": True},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o 11x11 Flank Radiometric Contrast only (Scene FiLM kept)",
    },
    "da_wo_film_only": {
        "model_kw": {"use_aligner": True, "use_rad": True, "use_film": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match w/o 4-Class Scene FiLM only (Flank Radiometric Contrast kept)",
    },
    "ds_stage_c": {
        "model_kw": {"use_aligner": True, "align_stage": "c"},
        "loss_kw": {"use_vol_ce": True, "use_vol32": False, "use_vol64": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DS-Align Stage C only (direct dense displacement, w/o Stages A+B)",
    },
    "da_unidir": {
        "model_kw": {"use_aligner": True, "bidir_match": False},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "DA-Match Unidirectional matching only (forward B->A_w)",
    },
    # Section 4: LocalMatch Search Radius Sensitivity
    "sens_r1": {
        "model_kw": {"use_aligner": True, "match_radius": 1},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "LocalMatchBlock radius r=1 (+-4px / +-8px)",
    },
    "sens_r3": {
        "model_kw": {"use_aligner": True, "match_radius": 3},
        "loss_kw": {"use_vol_ce": True, "use_dir_loss": True, "plain_loss": False},
        "desc": "LocalMatchBlock radius r=3 (+-12px / +-24px)",
    },
}


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_wall_abl_loss(out, batch, ep: int, warmup: int, lkw: dict):
    has_al = ("align" in out) and (out["align"] is not None)
    if has_al:
        al = out["align"]
        fl_gt = batch["flow_gt"].float()
        vg = batch["val_gt"].float()
        vsum = vg.sum().clamp_min(1.0)
        def _ch(p):
            return (torch.sqrt(((p.float() - fl_gt) ** 2).sum(dim=1, keepdim=True) + 0.25) - 0.5).mul(vg).sum() / vsum
        l_aff = _ch(al["flow_affine"])
        l_crs = _ch(al["flow_coarse"])
        l_fin = _ch(al["flow_ba"])
        use_v32 = lkw.get("use_vol_ce", True) and lkw.get("use_vol32", True)
        l_v32 = corr_volume_bilinear_ce(al["vol32_logits"], fl_gt, vg, R=4, step_px=16.0) if use_v32 else l_fin.new_tensor(0.0)
        use_v64 = lkw.get("use_vol_ce", True) and lkw.get("use_vol64", True)
        l_v64 = corr_volume_bilinear_ce(al["vol64_logits"], fl_gt - al["flow_coarse"].detach().float(), vg, R=3, step_px=8.0) if use_v64 else l_fin.new_tensor(0.0)
        e_fin = torch.sqrt(((al["flow_ba"].float() - fl_gt) ** 2).sum(dim=1, keepdim=True) + 0.25)
        ls = al["log_sigma"].float()
        l_nll = ((e_fin * torch.exp(-ls) + ls) * vg).sum() / vsum
        l_align = 0.25 * l_aff + 0.35 * l_crs + 1.0 * l_fin + 1.2 * l_v32 + 1.6 * l_v64 + 0.08 * l_nll
    else:
        l_align = out["logit_any"].new_tensor(0.0, dtype=torch.float32)

    vl, uw = batch["vl"], batch["uw"]
    l_any = _weighted_bce_dice(out["logit_any"], batch["t_any"], vl, hard_neg=uw, pos_boost=12.0, binarize_thr=0.25)
    l_scene = F.cross_entropy(out["scene_logit"].float(), batch["scene"], label_smoothing=0.05)
    if lkw.get("plain_loss", False):
        l_cd = 1.35 * l_any + 0.45 * l_scene
    else:
        l_ep = _weighted_bce_dice(out["logit_ep"], batch["t_ep"], vl, hard_neg=None, pos_boost=4.0)
        if lkw.get("use_dir_loss", True):
            l_e = _weighted_bce_dice(out["logit_early"], batch["t_early"], vl, hard_neg=uw, pos_boost=8.0, binarize_thr=0.22)
            l_l = _weighted_bce_dice(out["logit_late"], batch["t_late"], vl, hard_neg=uw, pos_boost=8.0, binarize_thr=0.22)
            l_cd = 0.55 * l_e + 0.55 * l_l + 1.35 * l_any + 0.20 * l_ep + 0.45 * l_scene
        else:
            l_cd = 1.35 * l_any + 0.20 * l_ep + 0.45 * l_scene

    w_al = (0.50 if ep < warmup else 0.22) if has_al else 0.0
    return l_cd + w_al * l_align


def run_wall_ablation(variant: str, epochs: int = 28):
    spec = ABLATION_SPECS[variant]
    out_dir = WALL_OUT / "ablations" / variant
    rep_path = out_dir / "report.json"
    if rep_path.exists():
        print(f"[WALL ABL {variant}] Already exists -> skipping", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(42)

    dev_rows = _load_jsonl(WALL_ROOT / "samples_dev.jsonl")
    test_rows = _load_jsonl(WALL_ROOT / "sealed_test" / "sealed_manifest.jsonl")
    train_full_ids = set(_load_list(WALL_ROOT / "list" / "full_train.txt"))
    val_core_ids = _load_list(WALL_ROOT / "list" / "core_val.txt")
    val_full_ids = _load_list(WALL_ROOT / "list" / "full_val.txt")
    test_core_ids = _load_list(WALL_ROOT / "list" / "core_test.txt")
    test_full_ids = _load_list(WALL_ROOT / "list" / "full_test.txt")

    targets = dict(np.load(WALL_TCACHE))
    id2t = {str(u): i for i, u in enumerate(targets["ids"])}
    train_rows = [r for r in dev_rows if r["id"] in train_full_ids]
    val_core_rows = [r for r in dev_rows if r["id"] in set(val_core_ids)]
    val_full_rows = [r for r in dev_rows if r["id"] in set(val_full_ids)]

    tr_ds = WallSGACDataset(train_rows, targets, id2t, WALL_PACK, WALL_ROOT, mode="train")
    vc_ds = WallSGACDataset(val_core_rows, targets, id2t, WALL_PACK, WALL_ROOT, mode="val")
    vf_ds = WallSGACDataset(val_full_rows, targets, id2t, WALL_PACK, WALL_ROOT, mode="val")
    te_ds = WallSGACDataset(test_rows, None, {}, WALL_PACK, WALL_ROOT, mode="test")

    weights = [1.0 if r["is_changed"] else (1.0 if r.get("in_core_lowchange", False) else 0.45) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    tr_l = DataLoader(tr_ds, batch_size=16, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    vc_l = DataLoader(vc_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    vf_l = DataLoader(vf_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    te_l = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = SGACNet(sem_dim=128, f_dim=64, out_res=128, **spec["model_kw"]).cuda()
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr_l), eta_min=1e-6)
    use_al = spec["model_kw"].get("use_aligner", True)
    print(f"[WALL ABL {variant}] {spec['desc']} | params={n_p:.2f}M epochs={epochs}", flush=True)

    best_f1 = -1.0; best_ep = 0; t0 = time.time()
    for ep in range(epochs):
        model.train(); n_b = 0
        for batch in tr_l:
            for k in ("sem_a", "sem_b", "f_a", "f_b", "wa", "wb", "oa", "ob", "ra", "rb",
                      "flow_gt", "val_gt", "t_early", "t_late", "t_any", "t_ep", "uw", "vl", "scene"):
                batch[k] = batch[k].cuda(non_blocking=True)
            if use_al:
                batch = apply_online_synthetic_shift_to_a(batch, max_shift_px=14.0, max_persp_px=6.0, prob=0.55)
            opt.zero_grad(set_to_none=True)
            mb = int(__import__("os").environ.get("MICRO_BS", "16"))
            bsz = batch["sem_a"].shape[0]
            if mb < bsz:
                n_chunks = (bsz + mb - 1) // mb
                for c0 in range(0, bsz, mb):
                    c1 = min(bsz, c0 + mb)
                    sub = {k: (v[c0:c1] if torch.is_tensor(v) else v) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(
                            sub["sem_a"], sub["sem_b"], sub["f_a"], sub["f_b"],
                            sub["wa"], sub["wb"], sub["oa"], sub["ob"],
                            sub["ra"], sub["rb"], detach_flow=(ep < 4),
                        )
                        loss = compute_wall_abl_loss(out, sub, ep, warmup=4, lkw=spec["loss_kw"]) * ((c1 - c0) / float(bsz))
                    loss.backward()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        batch["sem_a"], batch["sem_b"], batch["f_a"], batch["f_b"],
                        batch["wa"], batch["wb"], batch["oa"], batch["ob"],
                        batch["ra"], batch["rb"], detach_flow=(ep < 4),
                    )
                    loss = compute_wall_abl_loss(out, batch, ep, warmup=4, lkw=spec["loss_kw"])
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step(); sched.step()
            ema_d = min(0.992, (ep * len(tr_l) + n_b + 1) / (ep * len(tr_l) + n_b + 15.0))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
            n_b += 1

        if (ep + 1) in (6, 12, 16, 18, 20, 22, 24, 25, 26, 27, epochs):
            pv, al_st = evaluate_align_and_preds(ema, vc_l, val_core_rows, is_val=True, use_tta=False)
            sk = decode_pred_dict(pv, val_core_rows, tau_win=0.25, tau_pix=0.45, tau_chunk=0.58)
            m = evaluate_predictions(val_core_rows, sk, WALL_ROOT, is_sealed=False, with_taxonomy=False)
            f1 = m["at5m"]["F1"]
            is_best = f1 > best_f1
            if is_best:
                best_f1, best_ep = f1, ep + 1
                torch.save(ema.state_dict(), out_dir / "best.pt")
            print(f"[WALL ABL {variant}] Ep {ep+1:02d}/{epochs} ({time.time()-t0:4.0f}s) | AL med={al_st.get('pos_med_m', 0):.2f}m <=5m={al_st.get('pos_le5m_pct', 0):.1f}% | VAL_c F1={f1:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    ema.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    preds_val, _ = evaluate_align_and_preds(ema, vf_l, val_full_rows, is_val=True, use_tta=True)
    preds_test, _ = evaluate_align_and_preds(ema, te_l, test_rows, is_val=False, use_tta=True)
    _, al_vc = evaluate_align_and_preds(ema, vc_l, val_core_rows, is_val=True, use_tta=False)

    # Lock 3-param TAS-Decode on VAL_core identically to train_sgac_wall.py
    best_cfg, best_sc = None, -1.0
    for tw in (0.18, 0.25, 0.35):
        for tp in (0.35, 0.45, 0.55, 0.65):
            for tc in (0.50, 0.58, 0.66, 0.74):
                sk = decode_pred_dict(preds_val, val_core_rows, tw, tp, tc)
                m = evaluate_predictions(val_core_rows, sk, WALL_ROOT, is_sealed=False, with_taxonomy=False)
                sc = m["at5m"]["F1"] + (1.0 if m["at5m"]["P"] >= 79.0 else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_cfg = {"tau_win": tw, "tau_pix": tp, "tau_chunk": tc, "val_core_metrics": m["at5m"]}

    sk_val = decode_pred_dict(preds_val, val_full_rows, best_cfg["tau_win"], best_cfg["tau_pix"], best_cfg["tau_chunk"])
    sk_tst = decode_pred_dict(preds_test, test_rows, best_cfg["tau_win"], best_cfg["tau_pix"], best_cfg["tau_chunk"])

    rep = {
        "variant": variant, "desc": spec["desc"], "params_M": round(n_p, 2),
        "best_epoch": best_ep, "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "locked_cfg": best_cfg, "val_core_align": al_vc,
        "val_core": evaluate_predictions(val_full_rows, sk_val, WALL_ROOT, is_sealed=False, subset_ids=val_core_ids, with_taxonomy=True),
        "val_full": evaluate_predictions(val_full_rows, sk_val, WALL_ROOT, is_sealed=False, subset_ids=val_full_ids, with_taxonomy=False),
        "test_core": evaluate_predictions(test_rows, sk_tst, WALL_ROOT, is_sealed=True, subset_ids=test_core_ids, with_taxonomy=False),
        "test_full": evaluate_predictions(test_rows, sk_tst, WALL_ROOT, is_sealed=True, subset_ids=test_full_ids, with_taxonomy=False),
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    tc = rep["test_core"]["at5m"]; tf = rep["test_full"]["at5m"]
    print(f"[WALL ABL {variant}] FINAL | AL={al_vc['pos_med_m']:.2f}m(<=5m={al_vc['pos_le5m_pct']:.1f}%) | TEST_c P={tc['P']:.2f}% R={tc['R']:.2f}% F1={tc['F1']:.2f}% F1@2m={rep['test_core']['at2m']['F1']:.2f}% alm={rep['test_core']['stable_alarms']['count']}/164 | TEST_f={tf['F1']:.2f}%", flush=True)


def run_wall_tas_ablation():
    """Zero-retraining TAS-Decode breakdown directly on saved Full SGAC-Net (`bidir`) checkpoint!"""
    out_path = WALL_OUT / "ablations" / "tas_decode_breakdown.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = WALL_OUT / "sgac_single_best.pt"
    rep_file = WALL_OUT / "sgac_single_report.json"
    if not ckpt.exists() and (WALL_OUT / "bidir" / "sgac_single_best.pt").exists():
        ckpt = WALL_OUT / "bidir" / "sgac_single_best.pt"
        rep_file = WALL_OUT / "bidir" / "sgac_single_report.json"
    orig_rep = json.loads(rep_file.read_text("utf-8"))
    cfg = orig_rep["locked_cfg"]
    tw, tp, tc = cfg["tau_win"], cfg["tau_pix"], cfg["tau_chunk"]

    dev_rows = _load_jsonl(WALL_ROOT / "samples_dev.jsonl")
    test_rows = _load_jsonl(WALL_ROOT / "sealed_test" / "sealed_manifest.jsonl")
    val_core_ids = _load_list(WALL_ROOT / "list" / "core_val.txt")
    test_core_ids = _load_list(WALL_ROOT / "list" / "core_test.txt")
    test_full_ids = _load_list(WALL_ROOT / "list" / "full_test.txt")
    val_core_rows = [r for r in dev_rows if r["id"] in set(val_core_ids)]

    targets = dict(np.load(WALL_TCACHE))
    id2t = {str(u): i for i, u in enumerate(targets["ids"])}
    vc_ds = WallSGACDataset(val_core_rows, targets, id2t, WALL_PACK, WALL_ROOT, mode="val")
    te_ds = WallSGACDataset(test_rows, None, {}, WALL_PACK, WALL_ROOT, mode="test")
    vc_l = DataLoader(vc_ds, batch_size=16, shuffle=False, num_workers=2)
    te_l = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=2)

    model = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).cuda()
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    pv, _ = evaluate_align_and_preds(model, vc_l, val_core_rows, is_val=True, use_tta=True)
    pt, _ = evaluate_align_and_preds(model, te_l, test_rows, is_val=False, use_tta=True)

    def _raw_skel(pmap, rlist, tw_v, tp_v):
        out = {}
        for r in rlist:
            d = pmap[r["id"]]
            if d["p_win"] < tw_v:
                out[r["id"]] = np.zeros((512, 512), dtype=bool)
            else:
                m128 = d["p_any"].astype(np.float32) >= tp_v
                if not m128.any():
                    out[r["id"]] = np.zeros((512, 512), dtype=bool)
                else:
                    u512 = cv2.resize(m128.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                    out[r["id"]] = skeletonize(u512)
        return out

    configs = {
        "raw_050_no_gate": ("Raw thr=0.50 + Skeletonize (no gate, no TAS)", lambda p, rl: _raw_skel(p, rl, 0.0, 0.50)),
        "wo_tas_with_gate": (f"Scene Gate (tw={tw}) + Raw thr={tp} Skeletonize (NO-TAS)", lambda p, rl: _raw_skel(p, rl, tw, tp)),
        "tas_wo_win_gate": (f"TAS-Decode w/o Scene Gate (tw=0, tp={tp}, tc={tc})", lambda p, rl: decode_pred_dict(p, rl, 0.0, tp, tc)),
        "tas_wo_dedup": (f"TAS-Decode w/o Spatial Suppression (tw={tw}, tp={tp}, tc={tc}, r_cover=0.0)", lambda p, rl: decode_pred_dict(p, rl, tw, tp, tc, r_cover_m=0.0)),
        "tas_wo_chunk": (f"TAS-Decode w/o Chunk Pruning & Spatial Suppression (tw={tw}, tp={tp}, tc=0.0, r_cover=0.0)", lambda p, rl: decode_pred_dict(p, rl, tw, tp, 0.0, r_cover_m=0.0)),
        "tas_full": (f"Full TAS-Decode (tw={tw}, tp={tp}, tc={tc}, r_cover=5.0)", lambda p, rl: decode_pred_dict(p, rl, tw, tp, tc, r_cover_m=5.0)),
    }
    res = {}
    for k, (desc, fn) in configs.items():
        sv = fn(pv, val_core_rows)
        st_m = fn(pt, test_rows)
        mv = evaluate_predictions(val_core_rows, sv, WALL_ROOT, is_sealed=False, subset_ids=val_core_ids, with_taxonomy=False)
        mtc = evaluate_predictions(test_rows, st_m, WALL_ROOT, is_sealed=True, subset_ids=test_core_ids, with_taxonomy=False)
        mtf = evaluate_predictions(test_rows, st_m, WALL_ROOT, is_sealed=True, subset_ids=test_full_ids, with_taxonomy=False)
        res[k] = {"desc": desc, "val_core": mv, "test_core": mtc, "test_full": mtf}
        print(f"[TAS {k:18s}] TEST_c P={mtc['at5m']['P']:.2f}% R={mtc['at5m']['R']:.2f}% F1={mtc['at5m']['F1']:.2f}% F1@2m={mtc['at2m']['F1']:.2f}% alm={mtc['stable_alarms']['count']}/164 ({mtc['stable_alarms']['alarm_meters']:.1f}m) | TEST_f P={mtf['at5m']['P']:.2f}% F1={mtf['at5m']['F1']:.2f}%", flush=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_wrcd_ablation(variant: str, epochs: int = 30):
    spec = ABLATION_SPECS[variant]
    out_dir = WRCD_OUT / "ablations" / variant
    rep_path = out_dir / "report.json"
    if rep_path.exists():
        print(f"[WRCD ABL {variant}] Already exists -> skipping", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(42)

    pack_dir = WRCD_OUT / "stage1_road" / "view_pack"
    tr_names = _load_list(WRCD_DIR / "list" / "train_fit.txt")
    va_names = _load_list(WRCD_DIR / "list" / "train_val.txt")
    te_names = _load_list(WRCD_DIR / "list" / "test.txt")

    tr_ds = WRCDPairDataset(tr_names, WRCD_DIR, pack_dir, unaligned=True, augment=True)
    va_ds = WRCDPairDataset(va_names, WRCD_DIR, pack_dir, unaligned=True, augment=False)
    te_ds = WRCDPairDataset(te_names, WRCD_DIR, pack_dir, unaligned=True, augment=False)

    weights = [2.0 if p else 1.0 for p in tr_ds.pos_flags]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_ds), replacement=True)
    tr_l = DataLoader(tr_ds, batch_size=8, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    va_l = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    te_l = DataLoader(te_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    model = SGACNet(sem_dim=128, f_dim=64, out_res=512, max_persp_px=48.0, max_fine_px=20.0, **spec["model_kw"]).cuda()
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr_l), eta_min=1e-6)
    use_al = spec["model_kw"].get("use_aligner", True)
    lkw = spec["loss_kw"]
    print(f"[WRCD ABL {variant}] {spec['desc']} | params={n_p:.2f}M epochs={epochs}", flush=True)

    @torch.inference_mode()
    def _pred(net, loader, use_tta=False):
        net.eval()
        out_p, al_errs = {}, []
        for b in loader:
            dev = next(net.parameters()).device
            sa, sb = b["sem_a"].to(dev), b["sem_b"].to(dev)
            fa, fb = b["f_a"].to(dev), b["f_b"].to(dev)
            sta, stb = b["sa"].to(dev), b["sb"].to(dev)
            oa, ob = b["oa"].to(dev), b["ob"].to(dev)
            ra, rb = b["ra"].to(dev), b["rb"].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = net(sa, sb, fa, fb, sta, stb, oa, ob, ra, rb)
            pr = torch.sigmoid(o["logit_any_512"].float())[:, 0]
            if use_tta:
                def _hf(x): return torch.flip(x, [-1])
                def _hfo(x):
                    y = torch.flip(x, [-1]).clone(); y[:, 1] = -y[:, 1]; return y
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o2 = net(_hf(sa), _hf(sb), _hf(fa), _hf(fb), _hf(sta), _hf(stb), _hfo(oa), _hfo(ob), _hf(ra), _hf(rb))
                pr = 0.5 * (pr + torch.flip(torch.sigmoid(o2["logit_any_512"].float()), [-1])[:, 0])
            pr_np = pr.cpu().numpy()
            fl_p = o["flow_ba"].float().cpu().numpy()
            fl_g = b["flow_gt"].numpy()
            vg = b["val_gt"].numpy()[:, 0] > 0.5
            for j in range(len(b["fn"])):
                if vg[j].any():
                    al_errs.append(float(np.median(np.hypot(fl_p[j, 0] - fl_g[j, 0], fl_p[j, 1] - fl_g[j, 1])[vg[j]])))
                out_p[b["fn"][j]] = pr_np[j]
        arr = np.array(al_errs) if al_errs else np.array([0.0])
        return out_p, {"med_px": round(float(np.median(arr)), 2), "p90_px": round(float(np.percentile(arr, 90)), 2), "le5px_pct": round(float((arr <= 5.0).mean() * 100), 1)}

    best_f1 = -1.0; best_ep = 0; t0 = time.time()
    for ep in range(epochs):
        model.train(); n_b = 0
        for b in tr_l:
            for k in ("sem_a", "sem_b", "f_a", "f_b", "sa", "sb", "oa", "ob", "ra", "rb", "flow_gt", "val_gt", "y_any", "y_early", "y_late", "uw", "scene"):
                b[k] = b[k].cuda(non_blocking=True)
            if use_al:
                b["wa"] = b["sa"]
                b = apply_online_synthetic_shift_to_a(b, max_shift_px=12.0, max_persp_px=8.0, prob=0.50)
                b["sa"] = b["wa"]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model(b["sem_a"], b["sem_b"], b["f_a"], b["f_b"], b["sa"], b["sb"], b["oa"], b["ob"], b["ra"], b["rb"], detach_flow=(ep < 4))
            l_cd = 1.2 * wrcd_bce_dice(o["logit_any_512"], b["y_any"], b["uw"], 9.0) + 0.5 * wrcd_bce_dice(o["logit_any"], b["y_any"], b["uw"], 9.0) + 0.3 * F.cross_entropy(o["scene_logit"].float(), b["scene"], label_smoothing=0.05)
            if lkw.get("use_dir_loss", True) and not lkw.get("plain_loss", False):
                l_cd = l_cd + 0.45 * wrcd_bce_dice(o["logit_early_512"], b["y_early"], b["uw"], 8.0) + 0.45 * wrcd_bce_dice(o["logit_late_512"], b["y_late"], b["uw"], 8.0)
            loss = l_cd
            if use_al:
                al = o["align"]; fg = b["flow_gt"].float(); vg = b["val_gt"].float(); vs = vg.sum().clamp_min(1.0)
                def _ch(p): return (torch.sqrt(((p.float() - fg) ** 2).sum(1, keepdim=True) + 0.25) - 0.5).mul(vg).sum() / vs
                use_v32 = lkw.get("use_vol_ce", True) and lkw.get("use_vol32", True)
                lv32 = corr_volume_bilinear_ce(al["vol32_logits"], fg, vg, R=4, step_px=16.0) if use_v32 else fg.new_tensor(0.0)
                use_v64 = lkw.get("use_vol_ce", True) and lkw.get("use_vol64", True)
                lv64 = corr_volume_bilinear_ce(al["vol64_logits"], fg - al["flow_coarse"].detach().float(), vg, R=3, step_px=8.0) if use_v64 else fg.new_tensor(0.0)
                l_al = 0.3 * _ch(al["flow_affine"]) + 0.4 * _ch(al["flow_coarse"]) + 1.0 * _ch(al["flow_ba"]) + 1.2 * lv32 + 1.6 * lv64
                loss = l_cd + (0.50 if ep < 4 else 0.22) * l_al
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step(); sched.step()
            d_ema = min(0.99, (ep * len(tr_l) + n_b + 1) / (ep * len(tr_l) + n_b + 12.0))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d_ema).add_(pm, alpha=1.0 - d_ema)
            n_b += 1

        if (ep + 1) in (10, 15, 18, 20, 22, 24, 26, 28, epochs):
            pv, al_st = _pred(ema, va_l, use_tta=False)
            m = eval_wrcd_metrics(pv, va_names, WRCD_DIR, thr=0.50)
            f1 = m["pixel"]["F1"]
            is_best = f1 > best_f1
            if is_best:
                best_f1, best_ep = f1, ep + 1
                torch.save(ema.state_dict(), out_dir / "best.pt")
            print(f"[WRCD ABL {variant}] Ep {ep+1:02d}/{epochs} ({time.time()-t0:4.0f}s) | al={al_st['med_px']:.2f}px | VAL pix F1={f1:.2f}% cl5={m['centerline_5m']['F1']:.2f}%{' *BEST*' if is_best else ''}", flush=True)

    ema.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False))
    pv, al_va = _pred(ema, va_l, use_tta=True)
    pt, al_te = _pred(ema, te_l, use_tta=True)
    best_thr, best_vf1 = 0.5, -1.0
    for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.88, 0.90):
        f1 = eval_wrcd_metrics(pv, va_names, WRCD_DIR, thr=thr)["pixel"]["F1"]
        if f1 > best_vf1:
            best_vf1, best_thr = f1, thr
    m_val = eval_wrcd_metrics(pv, va_names, WRCD_DIR, thr=best_thr)
    m_tst = eval_wrcd_metrics(pt, te_names, WRCD_DIR, thr=best_thr)
    m_tst50 = eval_wrcd_metrics(pt, te_names, WRCD_DIR, thr=0.50)
    rep = {
        "variant": variant, "desc": spec["desc"], "params_M": round(n_p, 2),
        "best_epoch": best_ep, "thr": best_thr, "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "align_val": al_va, "align_test": al_te,
        "val": m_val, "test": m_tst, "test_at_050": m_tst50,
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[WRCD ABL {variant}] FINAL (thr={best_thr:.2f}, al_test={al_te['med_px']:.2f}px/p90={al_te['p90_px']:.2f}px) | TEST pix P={m_tst['pixel']['P']:.2f}% R={m_tst['pixel']['R']:.2f}% F1={m_tst['pixel']['F1']:.2f}% IoU={m_tst['pixel']['IoU']:.2f}% | cl5={m_tst['centerline_5m']['F1']:.2f}% | alm={m_tst['neg_alarms']['count']}/841 | @0.5 F1={m_tst50['pixel']['F1']:.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["wall", "wall_tas", "wrcd_unaligned"])
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    if args.dataset == "wall_tas":
        run_wall_tas_ablation()
        return
    vs = args.variants if args.variants else list(ABLATION_SPECS.keys())
    for v in vs:
        if args.dataset == "wall":
            run_wall_ablation(v, epochs=args.epochs or 28)
        else:
            run_wrcd_ablation(v, epochs=args.epochs or 30)


if __name__ == "__main__":
    main()
