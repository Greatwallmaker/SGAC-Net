import os
"""Train & Evaluate Zero-Flow Self-Supervised SGAC-Net on WallUnalignedCD (Self-Supervised Eq. 10 Alignment).

Uses ZERO ground-truth optical flow during training!
Only the Eq. (10) self-supervised alignment objective (L_cos^unch + L_tv + L_mag)
plus end-to-end change detection loss (L_CD) drives DS-Align.
Evaluates:
  1. Official sealed-test 1D centerline accuracy (659 pairs, validation-locked TAS-Decode)
  2. Exact sealed-test upstream registration error on all 440 analytical-flow pairs
     (276 changed positives + 440 all-flow), directly comparable to Table 3!
  3. Saves test probability & skeleton predictions for multi-axis regime stratification.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgac_net.models.sgac_net import SGACNet, warp_b_from_a  # noqa: E402
from train_wall import (  # noqa: E402
    DATA_ROOT,
    PACK_DIR,
    TARGET_CACHE,
    WallSGACDataset,
    _load_jsonl,
    _load_list,
    _weighted_bce_dice,
    apply_online_synthetic_shift_to_a,
    decode_pred_dict,
    evaluate_align_and_preds,
)
from sgac_net.utils.eval_metrics import evaluate_predictions  # noqa: E402
from build_train_targets import build_128_targets  # noqa: E402


def compute_sgac_zeroflow_loss(out, batch, epoch: int, warmup_epochs: int = 3):
    """Exact Eq. (10) zero-flow self-supervised alignment loss + L_CD (ZERO GT flow touched!).

    Strictly matches S2Looking & KH23 Eq. (10): frozen season-invariant DINOv3 semantic cosine
    consistency strictly over unchanged pixels (no border-dropping cheat, no cross-season texture drift),
    plus total-variation smoothness and mild displacement-magnitude regularization.
    """
    al = out["align"]
    t_any = batch["t_any"].float()  # (B, 1, 128, 128)
    vl = batch["vl"].float()        # (B, 1, 128, 128)
    unch32 = ((F.avg_pool2d(t_any, 4) < 0.05) & (F.avg_pool2d(vl, 4) > 0.50)).float()

    sem_a = batch["sem_a"].detach().float()
    sem_b = batch["sem_b"].detach().float()

    def _cos_sem_unch(fl):
        sem_aw = warp_b_from_a(sem_a, fl.float())
        cs = (F.normalize(sem_b, dim=1, eps=1e-5) * F.normalize(sem_aw, dim=1, eps=1e-5)).sum(dim=1, keepdim=True)
        return ((1.0 - cs) * unch32).sum() / unch32.sum().clamp_min(1.0)

    gate = torch.sigmoid(out["flow_gate_logit"].float()) if "flow_gate_logit" in out else 1.0
    fl_aff = al["flow_affine"].float() * gate
    fl_crs = al["flow_coarse"].float() * gate
    fl_fin = out["flow_ba"].float()

    l_cos = 0.25 * _cos_sem_unch(fl_aff) + 0.25 * _cos_sem_unch(fl_crs) + 1.00 * _cos_sem_unch(fl_fin)
    l_tv = (fl_fin[:, :, 1:, :] - fl_fin[:, :, :-1, :]).abs().mean() + (fl_fin[:, :, :, 1:] - fl_fin[:, :, :, :-1]).abs().mean()
    l_mag = torch.sqrt(fl_fin.square().sum(dim=1) + 1e-4).mean() / 16.0

    # Exact Eq. (10) weights (same family as S2Looking/KH23)
    l_align = 0.15 * l_cos + 0.012 * l_tv + 0.002 * l_mag

    # 2) Identical Direction-Asymmetric Change Detection Loss as supervised SGAC-Net
    uw = batch["uw"]
    l_early = _weighted_bce_dice(out["logit_early"], batch["t_early"], vl, hard_neg=uw, pos_boost=8.0, binarize_thr=0.22)
    l_late = _weighted_bce_dice(out["logit_late"], batch["t_late"], vl, hard_neg=uw, pos_boost=8.0, binarize_thr=0.22)
    l_any = _weighted_bce_dice(out["logit_any"], batch["t_any"], vl, hard_neg=uw, pos_boost=12.0, binarize_thr=0.25)
    l_ep = _weighted_bce_dice(out["logit_ep"], batch["t_ep"], vl, hard_neg=None, pos_boost=4.0)
    l_scene = F.cross_entropy(out["scene_logit"].float(), batch["scene"], label_smoothing=0.05)

    l_cd = 0.55 * l_early + 0.55 * l_late + 1.35 * l_any + 0.20 * l_ep + 0.45 * l_scene
    total = l_cd + l_align
    return total, {
        "tot": float(total.detach()),
        "cd": float(l_cd.detach()),
        "cos": float(l_cos.detach()),
        "tv": float(l_tv.detach()),
        "mag_px": float(torch.sqrt(fl_fin.square().sum(dim=1) + 1e-4).mean().detach()),
    }


@torch.inference_mode()
def eval_sealed_registration(model, test_rows, pack_dir: Path, data_root: Path):
    """Evaluate exact upstream registration error on all 440 sealed analytical-flow test pairs (Table 3 parity)."""
    model.eval()
    dev = next(model.parameters()).device
    test_ds = WallSGACDataset(test_rows, None, {}, pack_dir, data_root, mode="test")
    loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    row_by_id = {r["id"]: r for r in test_rows}
    aux_dir = data_root / "sealed_test" / "aux"

    pos_errs, all_errs = [], []
    raw_pos, raw_all = [], []
    for batch in loader:
        sem_a = batch["sem_a"].to(dev)
        sem_b = batch["sem_b"].to(dev)
        f_a = batch["f_a"].to(dev)
        f_b = batch["f_b"].to(dev)
        wa = batch["wa"].to(dev)
        wb = batch["wb"].to(dev)
        oa = batch["oa"].to(dev)
        ob = batch["ob"].to(dev)
        ra = batch["ra"].to(dev)
        rb = batch["rb"].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(sem_a, sem_b, f_a, f_b, wa, wb, oa, ob, ra, rb)
        fl = out["flow_ba"].float().cpu().numpy()

        for j, u in enumerate(batch["id"]):
            ap = aux_dir / f"{u}.npz"
            if not ap.exists():
                continue
            with np.load(ap) as z:
                fl_gt = z["flow_ba"].astype(np.float32)
                vg = z["valid_ba"].astype(np.float32) > 0.5
            if not vg.any():
                continue
            r = row_by_id[u]
            dx, dy = float(r["dx"]), float(r["dy"])
            dm = np.hypot((fl[j, 0] - fl_gt[0]) * dx, (fl[j, 1] - fl_gt[1]) * dy)
            rm = np.hypot(fl_gt[0] * dx, fl_gt[1] * dy)
            em = float(np.median(dm[vg]))
            er = float(np.median(rm[vg]))
            all_errs.append(em)
            raw_all.append(er)
            if r["is_changed"]:
                pos_errs.append(em)
                raw_pos.append(er)

    def _summ(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n": int(len(a)),
            "med_m": round(float(np.median(a)), 2),
            "p90_m": round(float(np.percentile(a, 90)), 2),
            "le2m_pct": round(float((a <= 2.0).mean() * 100.0), 1),
            "le5m_pct": round(float((a <= 5.0).mean() * 100.0), 1),
        }

    return {
        "changed_pos": _summ(pos_errs),
        "all_flow": _summ(all_errs),
        "raw_pos": _summ(raw_pos),
        "raw_all": _summ(raw_all),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_gate", type=float, default=1.0, help="Initial flow_gate_logit (1.0 -> sigmoid=0.73)")
    ap.add_argument("--out_dir", type=Path, default=Path(os.environ.get("SGAC_OUT_WALL_NOFLOW", str(Path(os.environ.get("SGAC_OUT_WALL", "./outputs/wall")) / "noflow"))))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = _load_jsonl(DATA_ROOT / "samples_dev.jsonl")
    test_rows = _load_jsonl(DATA_ROOT / "sealed_test" / "sealed_manifest.jsonl")
    train_full_ids = set(_load_list(DATA_ROOT / "list" / "full_train.txt"))
    val_core_ids = _load_list(DATA_ROOT / "list" / "core_val.txt")
    val_full_ids = _load_list(DATA_ROOT / "list" / "full_val.txt")
    test_core_ids = _load_list(DATA_ROOT / "list" / "core_test.txt")
    test_full_ids = _load_list(DATA_ROOT / "list" / "full_test.txt")

    targets = build_128_targets(DATA_ROOT, dev_rows, TARGET_CACHE)
    id2t = {str(u): i for i, u in enumerate(targets["ids"])}

    train_rows = [r for r in dev_rows if r["id"] in train_full_ids]
    val_full_rows = [r for r in dev_rows if r["id"] in set(val_full_ids)]
    val_core_rows = [r for r in dev_rows if r["id"] in set(val_core_ids)]

    train_ds = WallSGACDataset(train_rows, targets, id2t, PACK_DIR, DATA_ROOT, mode="train")
    val_core_ds = WallSGACDataset(val_core_rows, targets, id2t, PACK_DIR, DATA_ROOT, mode="val")
    val_full_ds = WallSGACDataset(val_full_rows, targets, id2t, PACK_DIR, DATA_ROOT, mode="val")
    test_full_ds = WallSGACDataset(test_rows, None, {}, PACK_DIR, DATA_ROOT, mode="test")

    weights = [1.0 if r["is_changed"] else (1.0 if r.get("in_core_lowchange", False) else 0.45) for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    val_core_loader = DataLoader(val_core_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    val_full_loader = DataLoader(val_full_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_full_loader = DataLoader(test_full_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = SGACNet(sem_dim=128, f_dim=64, out_res=128, use_aligner=True).cuda()
    with torch.no_grad():
        model.flow_gate_logit.fill_(args.init_gate)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader), eta_min=1e-6)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[SGAC-ZeroFlow] params={n_params:.2f}M init_gate={args.init_gate} (sig={torch.sigmoid(torch.tensor(args.init_gate)):.3f}) train={len(train_rows)} epochs={args.epochs}", flush=True)

    best_f1 = -1.0
    best_ep = 0
    t_all = time.time()

    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        acc = {"tot": 0.0, "cd": 0.0, "cos": 0.0, "tv": 0.0, "mag_px": 0.0}
        n_b = 0
        detach_flow = (ep < args.warmup_epochs)

        for batch in train_loader:
            for k in ("sem_a", "sem_b", "f_a", "f_b", "wa", "wb", "oa", "ob", "ra", "rb",
                      "flow_gt", "val_gt", "t_early", "t_late", "t_any", "t_ep", "uw", "vl", "scene"):
                batch[k] = batch[k].cuda(non_blocking=True)

            # Pure zero-flow training on native unaligned pairs (zero synthetic flow GT used!)
            batch["flow_gt"] = torch.zeros_like(batch["flow_gt"])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    batch["sem_a"], batch["sem_b"], batch["f_a"], batch["f_b"],
                    batch["wa"], batch["wb"], batch["oa"], batch["ob"],
                    batch["ra"], batch["rb"], detach_flow=detach_flow,
                )
                out["flow_gate_logit"] = model.flow_gate_logit
                loss, info = compute_sgac_zeroflow_loss(out, batch, ep, warmup_epochs=args.warmup_epochs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

            ema_d = min(0.992, (ep * len(train_loader) + n_b + 1) / (ep * len(train_loader) + n_b + 15.0))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

            for k in acc:
                acc[k] += info[k]
            n_b += 1

        if (ep + 1) in (1, 3, 5, 9, 12) or (ep + 1) >= 15:
            preds_val, al_st = evaluate_align_and_preds(ema_model, val_core_loader, val_core_rows, is_val=True, use_tta=False)
            skels = decode_pred_dict(preds_val, val_core_rows, tau_win=0.25, tau_pix=0.45, tau_chunk=0.58)
            m = evaluate_predictions(val_core_rows, skels, DATA_ROOT, is_sealed=False, with_taxonomy=False)
            f1 = m["at5m"]["F1"]
            is_best = f1 > best_f1
            gate_v = float(torch.sigmoid(ema_model.flow_gate_logit).item())
            if is_best:
                best_f1 = f1
                best_ep = ep + 1
                torch.save({"model": ema_model.state_dict(), "epoch": best_ep, "val_f1": best_f1, "align": al_st, "gate": gate_v}, args.out_dir / "sgac_zeroflow_best.pt")
            mark = " *BEST*" if is_best else ""
            print(
                f"[SGAC-ZeroFlow] Ep {ep+1:02d}/{args.epochs} ({time.time()-t0:4.1f}s) "
                f"tot={acc['tot']/n_b:.3f} cos={acc['cos']/n_b:.3f} mag={acc['mag_px']/n_b:.1f}px gate={gate_v:.3f} | "
                f"AL pos med={al_st['pos_med_m']:.2f}m <=2m={al_st['pos_le2m_pct']:.1f}% <=5m={al_st['pos_le5m_pct']:.1f}% p90={al_st['pos_p90_m']:.2f}m | "
                f"VAL P={m['at5m']['P']:.2f}% R={m['at5m']['R']:.2f}% F1={f1:.2f}% F1@2={m['at2m']['F1']:.2f}% "
                f"alm={m['stable_alarms']['count']}/{m['n_neg']}{mark}",
                flush=True,
            )

    print(f"[SGAC-ZeroFlow] Finished in {(time.time()-t_all)/60:.1f}m | best Ep {best_ep} F1@5m={best_f1:.2f}%", flush=True)
    st = torch.load(args.out_dir / "sgac_zeroflow_best.pt", map_location="cpu", weights_only=False)
    ema_model.load_state_dict(st["model"])

    preds_val, _ = evaluate_align_and_preds(ema_model, val_full_loader, val_full_rows, is_val=True, use_tta=True)
    preds_test, _ = evaluate_align_and_preds(ema_model, test_full_loader, test_rows, is_val=False, use_tta=True)
    _, al_val_core = evaluate_align_and_preds(ema_model, val_core_loader, val_core_rows, is_val=True, use_tta=False)
    test_reg_rows = [r for r in test_rows if r["id"] in set(test_core_ids)]
    assert len(test_reg_rows) == 440, f"Expected 440 WallUnalignedCD-Reg pairs, got {len(test_reg_rows)}"
    reg_test = eval_sealed_registration(ema_model, test_reg_rows, PACK_DIR, DATA_ROOT)
    assert reg_test["changed_pos"]["n"] == 276 and reg_test["all_flow"]["n"] == 440, f"Unexpected Reg counts: {reg_test}"

    best_cfg = None
    best_score = -1.0
    for tw in (0.18, 0.25, 0.35):
        for tp in (0.35, 0.45, 0.55, 0.65):
            for tc in (0.50, 0.58, 0.66, 0.74):
                sk = decode_pred_dict(preds_val, val_core_rows, tw, tp, tc)
                m = evaluate_predictions(val_core_rows, sk, DATA_ROOT, is_sealed=False, with_taxonomy=False)
                sc = m["at5m"]["F1"] + (1.0 if m["at5m"]["P"] >= 79.0 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_cfg = {"tau_win": tw, "tau_pix": tp, "tau_chunk": tc, "val_core_metrics": m["at5m"]}

    sk_val = decode_pred_dict(preds_val, val_full_rows, best_cfg["tau_win"], best_cfg["tau_pix"], best_cfg["tau_chunk"])
    sk_test = decode_pred_dict(preds_test, test_rows, best_cfg["tau_win"], best_cfg["tau_pix"], best_cfg["tau_chunk"])

    # Also save test predictions compactly for Item 5 multi-axis stratification!
    np.savez_compressed(
        args.out_dir / "test_preds_zeroflow.npz",
        ids=np.array([r["id"] for r in test_rows]),
        skels=np.stack([sk_test[r["id"]].astype(np.uint8) for r in test_rows], axis=0),
    )

    rep = {
        "model": "SGAC-Net (Zero-Flow Self-Supervised on WallUnalignedCD)",
        "params_M": round(n_params, 2),
        "best_epoch": st["epoch"],
        "final_gate": round(float(torch.sigmoid(ema_model.flow_gate_logit).item()), 4),
        "locked_cfg": best_cfg,
        "val_core_align": al_val_core,
        "sealed_test_registration_440": reg_test,
        "val_core": evaluate_predictions(val_full_rows, sk_val, DATA_ROOT, is_sealed=False, subset_ids=val_core_ids, with_taxonomy=True),
        "val_full": evaluate_predictions(val_full_rows, sk_val, DATA_ROOT, is_sealed=False, subset_ids=val_full_ids, with_taxonomy=True),
        "test_core": evaluate_predictions(test_rows, sk_test, DATA_ROOT, is_sealed=True, subset_ids=test_core_ids, with_taxonomy=False),
        "test_full": evaluate_predictions(test_rows, sk_test, DATA_ROOT, is_sealed=True, subset_ids=test_full_ids, with_taxonomy=False),
    }
    (args.out_dir / "sgac_zeroflow_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    tf = rep["test_full"]
    print("\n=== SGAC-NET ZERO-FLOW SELF-SUPERVISED FINAL REPORT ===", flush=True)
    print(f"Gate={rep['final_gate']} | Locked TAS={best_cfg['tau_win']}/{best_cfg['tau_pix']}/{best_cfg['tau_chunk']}", flush=True)
    print(f"VAL_core Align (232): med={al_val_core['pos_med_m']}m p90={al_val_core['pos_p90_m']}m <=2m={al_val_core['pos_le2m_pct']}% <=5m={al_val_core['pos_le5m_pct']}%", flush=True)
    print(f"TEST Reg (276 pos): {reg_test['changed_pos']}", flush=True)
    print(f"TEST Reg (440 all): {reg_test['all_flow']}", flush=True)
    print(f"TEST_full (659): P={tf['at5m']['P']:.2f}% R={tf['at5m']['R']:.2f}% clF1@5m={tf['at5m']['F1']:.2f}% clF1@2m={tf['at2m']['F1']:.2f}% FA={tf['stable_alarms']['count']}/{tf['n_neg']} FA_len={tf['stable_alarms'].get('alarm_meters', 0):.1f}m", flush=True)


if __name__ == "__main__":
    main()
