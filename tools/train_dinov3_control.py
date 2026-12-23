"""Controlled Same-Backbone Baseline on WallUnalignedCD_20261125:
  1. `DINOv3-SiamUNet (raw)`:    exact same leak-free Stage-1 DINOv3 SAT-493M features (`sem + f + rgb`),
                                 standard Siamese-UNet pixel-difference decoder (NO DS-Align, NO DA-Match, NO TAS-Decode).
  2. `RoMaV2 + DINOv3-SiamUNet`: exact same DINOv3 backbone + Stage-2 RoMaV2 pre-aligned features,
                                 standard Siamese-UNet pixel-difference decoder.

Directly isolates our proposed modules' true gain OVER identical DINOv3 SAT-493M pretraining!
"""
import os
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sgac_net.models.sgac_net import ConvGN, ResGN, warp_b_from_a  # noqa: E402
from sgac_net.utils.eval_metrics import evaluate_predictions  # noqa: E402
from build_train_targets import build_128_targets  # noqa: E402


DATA_ROOT = Path(os.environ.get("SGAC_WALL_DATA", "./data/WallUnalignedCD"))
PACK_DIR = Path(os.environ.get("SGAC_VIEW_PACK", "./outputs/stage1_wall/view_pack"))
ALIGN_DIR = Path(os.environ.get("SGAC_ALIGN_DIR", "./outputs/stage2_align"))
TARGET_CACHE = Path(os.environ.get("SGAC_TARGET_CACHE", "./outputs/targets_128_dev.npz"))
OUT_BASE = Path(os.environ.get("SGAC_OUT_WALL", "./outputs/wall"))


def _load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _load_list(path: Path):
    return [x.strip() for x in path.read_text("utf-8").splitlines() if x.strip()]


def _dihedral_map(arr: np.ndarray, k: int, flip: int):
    a = arr
    if k > 0:
        a = np.rot90(a, k, axes=(-2, -1))
    if flip:
        a = a[..., ::-1]
    return np.ascontiguousarray(a)


def _dihedral_flow(flow: np.ndarray, k: int, flip: int):
    fx, fy = flow[0], flow[1]
    if k > 0:
        for _ in range(k):
            fx, fy = np.rot90(fy, 1), np.rot90(-fx, 1)
    if flip:
        fx = -fx[:, ::-1]
        fy = fy[:, ::-1]
    return np.ascontiguousarray(np.stack([fx, fy], axis=0))


class DINOv3SiamUNet(nn.Module):
    """Standard Siamese-UNet pixel-difference decoder directly on Stage-1 DINOv3 SAT-493M features."""
    def __init__(self, sem_dim: int = 128, f_dim: int = 64):
        super().__init__()
        self.enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
        self.enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
        self.enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))

        self.bot = nn.Sequential(ConvGN(160 * 3, 160, 3, 1), ResGN(160))
        self.dec64 = nn.Sequential(ConvGN(160 + 96 * 3, 96, 3, 1), ResGN(96))
        self.dec128 = nn.Sequential(ConvGN(96 + 64 * 3, 64, 3, 1), ResGN(64))
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, sem_a, sem_b, f_a, f_b, rgb_a, rgb_b, flow_ba=None):
        if flow_ba is not None:
            sem_a = warp_b_from_a(sem_a, flow_ba)
            f_a = warp_b_from_a(f_a, flow_ba)
            rgb_a = warp_b_from_a(rgb_a, flow_ba)
        ra = F.avg_pool2d(rgb_a, 2)
        rb = F.avg_pool2d(rgb_b, 2)

        e128_a = self.enc128(torch.cat([f_a, ra], dim=1))
        e128_b = self.enc128(torch.cat([f_b, rb], dim=1))
        e64_a = self.enc64(e128_a)
        e64_b = self.enc64(e128_b)
        e32_a = self.enc32(torch.cat([e64_a, F.interpolate(sem_a, (64, 64), mode="bilinear", align_corners=False)], dim=1))
        e32_b = self.enc32(torch.cat([e64_b, F.interpolate(sem_b, (64, 64), mode="bilinear", align_corners=False)], dim=1))

        b32 = self.bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], dim=1))
        d64 = self.dec64(torch.cat([F.interpolate(b32, (64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()], dim=1))
        d128 = self.dec128(torch.cat([F.interpolate(d64, (128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()], dim=1))
        return self.head(d128)


class ControlDataset(Dataset):
    def __init__(self, rows, targets, id2t, pack_dir: Path, align_dir: Path, use_romav2: bool, mode: str):
        self.rows = rows
        self.targets = targets
        self.id2t = id2t
        self.use_romav2 = use_romav2
        self.mode = mode
        meta = json.loads((pack_dir / "meta.json").read_text("utf-8"))
        self.p2i = meta["pair_to_idx"]
        self.mm_sem = np.memmap(pack_dir / "sem.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["sem"]))
        self.mm_f = np.memmap(pack_dir / "f.fp16", dtype=np.float16, mode="r", shape=tuple(meta["shapes"]["f"]))
        self.mm_rgb = np.memmap(pack_dir / "rgb256.u8", dtype=np.uint8, mode="r", shape=tuple(meta["shapes"]["rgb256"]))
        self.flows = {}
        if use_romav2:
            for r in rows:
                u = r["id"]
                fp = align_dir / f"{u}.npz"
                if not fp.is_file():
                    raise FileNotFoundError(
                        f"Missing offline RoMa v2 displacement file {fp}. "
                        f"Run `python tools/align_romav2.py --split all --out_dir {align_dir}` first."
                    )
                with np.load(fp) as z:
                    self.flows[u] = np.nan_to_num(z["flow_ba"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        u = r["id"]
        ia, ib = self.p2i[f"{u}_A"], self.p2i[f"{u}_B"]
        sem_a = np.array(self.mm_sem[ia], dtype=np.float32)
        sem_b = np.array(self.mm_sem[ib], dtype=np.float32)
        f_a = np.array(self.mm_f[ia], dtype=np.float32)
        f_b = np.array(self.mm_f[ib], dtype=np.float32)
        ra = np.array(self.mm_rgb[ia], dtype=np.float32) / 255.0
        rb = np.array(self.mm_rgb[ib], dtype=np.float32) / 255.0
        fl = self.flows[u].copy() if self.use_romav2 else np.zeros((2, 64, 64), dtype=np.float32)

        if self.targets is not None and u in self.id2t:
            ti = self.id2t[u]
            ta = (np.array(self.targets["t_any"][ti], dtype=np.float32) > 0.25).astype(np.float32)
            vl = np.array(self.targets["valid_lbl"][ti], dtype=np.float32)
        else:
            ta = np.zeros((128, 128), dtype=np.float32)
            vl = np.ones((128, 128), dtype=np.float32)

        if self.mode == "train":
            k, f = np.random.randint(0, 4), np.random.randint(0, 2)
            if k or f:
                sem_a = _dihedral_map(sem_a, k, f); sem_b = _dihedral_map(sem_b, k, f)
                f_a = _dihedral_map(f_a, k, f); f_b = _dihedral_map(f_b, k, f)
                ra = _dihedral_map(ra, k, f); rb = _dihedral_map(rb, k, f)
                fl = _dihedral_flow(fl, k, f)
                ta = _dihedral_map(ta, k, f); vl = _dihedral_map(vl, k, f)
        return {
            "id": u,
            "sem_a": torch.from_numpy(sem_a), "sem_b": torch.from_numpy(sem_b),
            "f_a": torch.from_numpy(f_a), "f_b": torch.from_numpy(f_b),
            "ra": torch.from_numpy(ra), "rb": torch.from_numpy(rb),
            "fl": torch.from_numpy(fl),
            "ta": torch.from_numpy(ta[None]), "vl": torch.from_numpy(vl[None]),
        }


def run_control(warp_mode: str, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    use_romav2 = (warp_mode == "romav2")
    tag = f"dinov3_siamunet_{warp_mode}"
    dev_rows = _load_jsonl(args.data_root / "samples_dev.jsonl")
    test_rows = _load_jsonl(args.data_root / "sealed_test" / "sealed_manifest.jsonl")
    train_ids = set(_load_list(args.data_root / "list" / "full_train.txt"))
    val_core_ids = _load_list(args.data_root / "list" / "core_val.txt")
    val_full_ids = _load_list(args.data_root / "list" / "full_val.txt")
    test_core_ids = _load_list(args.data_root / "list" / "core_test.txt")
    test_full_ids = _load_list(args.data_root / "list" / "full_test.txt")

    targets = build_128_targets(args.data_root, dev_rows, args.target_cache)
    id2t = {str(u): i for i, u in enumerate(targets["ids"])}
    train_rows = [r for r in dev_rows if r["id"] in train_ids]
    val_full_rows = [r for r in dev_rows if r["id"] in set(val_full_ids)]
    val_core_rows = [r for r in dev_rows if r["id"] in set(val_core_ids)]

    tr_ds = ControlDataset(train_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "train")
    vc_ds = ControlDataset(val_core_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "val")
    vf_ds = ControlDataset(val_full_rows, targets, id2t, args.pack_dir, args.align_dir, use_romav2, "val")
    te_ds = ControlDataset(test_rows, None, {}, args.pack_dir, args.align_dir, use_romav2, "test")

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    vc_loader = DataLoader(vc_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    vf_loader = DataLoader(vf_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = DINOv3SiamUNet().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tr_loader), eta_min=1e-6)
    print(f"[{tag}] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | epochs={args.epochs}", flush=True)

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
    for ep in range(args.epochs):
        model.train()
        for b in tr_loader:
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
            loss = bce + dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        if (ep + 1) in (5, 10, 15, 20, 25, args.epochs):
            pv = _predict(vc_loader)
            sk = _to_skels(pv, 0.55)
            m = evaluate_predictions(val_core_rows, sk, args.data_root, is_sealed=False, with_taxonomy=False)
            f1 = m["at5m"]["F1"]
            if f1 > best_f1:
                best_f1 = f1; best_ep = ep + 1
                torch.save(model.state_dict(), args.out_dir / f"{tag}_best.pt")
            print(f"[{tag}] Ep {ep+1:02d}/{args.epochs} | VAL_c P={m['at5m']['P']:.2f}% R={m['at5m']['R']:.2f}% F1={f1:.2f}% alm={m['stable_alarms']['count']}/{m['n_neg']}", flush=True)

    model.load_state_dict(torch.load(args.out_dir / f"{tag}_best.pt", map_location="cpu", weights_only=False))
    pv = _predict(vf_loader)
    pt = _predict(te_loader)
    # Sweep threshold generously on VAL_core
    best_thr, best_ma, best_vf1 = 0.5, 16, -1.0
    for thr in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90):
        for ma in (0, 16):
            sk = _to_skels({u: pv[u] for u in val_core_ids}, thr, ma)
            f1 = evaluate_predictions(val_core_rows, sk, args.data_root, is_sealed=False, with_taxonomy=False)["at5m"]["F1"]
            if f1 > best_vf1:
                best_vf1, best_thr, best_ma = f1, thr, ma

    sk_v = _to_skels(pv, best_thr, best_ma)
    sk_t = _to_skels(pt, best_thr, best_ma)
    rep = {
        "model": tag, "best_epoch": best_ep, "thr": best_thr, "min_area_128": best_ma,
        "val_core": evaluate_predictions(val_full_rows, sk_v, args.data_root, is_sealed=False, subset_ids=val_core_ids, with_taxonomy=True),
        "val_full": evaluate_predictions(val_full_rows, sk_v, args.data_root, is_sealed=False, subset_ids=val_full_ids, with_taxonomy=True),
        "test_core": evaluate_predictions(test_rows, sk_t, args.data_root, is_sealed=True, subset_ids=test_core_ids, with_taxonomy=False),
        "test_full": evaluate_predictions(test_rows, sk_t, args.data_root, is_sealed=True, subset_ids=test_full_ids, with_taxonomy=False),
    }
    (args.out_dir / f"{tag}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    vc, tc, tf = rep["val_core"]["at5m"], rep["test_core"]["at5m"], rep["test_full"]["at5m"]
    print(f"[{tag}] FINAL (thr={best_thr:.2f}, ma={best_ma}) | VAL_c P={vc['P']:.2f}% R={vc['R']:.2f}% F1={vc['F1']:.2f}% alm={rep['val_core']['stable_alarms']['count']}/{rep['val_core']['n_neg']} | TEST_c P={tc['P']:.2f}% R={tc['R']:.2f}% F1={tc['F1']:.2f}% F1@2={rep['test_core']['at2m']['F1']:.2f}% alm={rep['test_core']['stable_alarms']['count']}/{rep['test_core']['n_neg']} | TEST_f F1={tf['F1']:.2f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["raw", "romav2", "all"], default="raw",
                    help="Run unaligned raw control, offline RoMa v2 control, or both.")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_root", type=Path, default=DATA_ROOT)
    ap.add_argument("--pack_dir", type=Path, default=PACK_DIR)
    ap.add_argument("--align_dir", type=Path, default=ALIGN_DIR)
    ap.add_argument("--target_cache", type=Path, default=TARGET_CACHE)
    ap.add_argument("--out_dir", type=Path, default=OUT_BASE)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("raw", "all"):
        run_control("raw", args)
    if args.mode in ("romav2", "all"):
        run_control("romav2", args)


if __name__ == "__main__":
    main()
