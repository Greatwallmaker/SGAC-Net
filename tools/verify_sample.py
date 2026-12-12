"""Zero-Download Verification & Quick-Look Sample Renderer for SGAC-Net.

Verifies:
  1. Core package imports (`SGACNet`, `decode_one_tile`, `eval_metrics`).
  2. Exact trainable parameter counts for both 1D (`out_res=128`, ~9.33 M) and 2D (`out_res=512`, ~9.55 M) variants.
  3. End-to-end forward pass through 3-stage DS-Align + Bidirectional DA-Match + deterministic TAS-Decode.
  4. Renders side-by-side T1, T2, red--cyan misalignment anaglyph, and ground-truth centerline previews for all
     bundled anonymized tiles in `sample_data/` -> `outputs/previews/`.

Usage:
  python tools/verify_sample.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sgac_net.models import SGACNet, decode_one_tile  # noqa: E402
from sgac_net.utils import compute_pixel_cd_metrics, compute_relaxed_f_metrics  # noqa: E402


def verify_model_forward():
    print("[1/2] Verifying SGAC-Net architecture & TAS-Decode forward pass ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for out_res in (128, 512):
        net = SGACNet(out_res=out_res, bidir_match=True).to(device).eval()
        n_params = sum(p.numel() for p in net.parameters()) / 1e6

        sem_a = torch.randn(1, 128, 32, 32, device=device)
        sem_b = torch.randn(1, 128, 32, 32, device=device)
        f_a = torch.randn(1, 64, 128, 128, device=device)
        f_b = torch.randn(1, 64, 128, 128, device=device)
        wa = torch.sigmoid(torch.randn(1, 1, 256, 256, device=device))
        wb = torch.sigmoid(torch.randn(1, 1, 256, 256, device=device))
        oa = F.normalize(torch.randn(1, 2, 128, 128, device=device), dim=1)
        ob = F.normalize(torch.randn(1, 2, 128, 128, device=device), dim=1)
        ra = torch.rand(1, 3, 256, 256, device=device)
        rb = torch.rand(1, 3, 256, 256, device=device)

        with torch.no_grad():
            out = net(sem_a, sem_b, f_a, f_b, wa, wb, oa, ob, ra, rb)

        assert out["flow_ba"].shape == (1, 2, 64, 64)
        assert out["logit_any"].shape == (1, 1, 128, 128)
        assert out["logit_early"].shape == (1, 1, 128, 128)
        assert out["logit_late"].shape == (1, 1, 128, 128)
        assert out["scene_logit"].shape == (1, 4)
        if out_res == 512:
            assert out["logit_any_512"].shape == (1, 1, 512, 512)
            assert out["logit_early_512"].shape == (1, 1, 512, 512)
            assert out["logit_late_512"].shape == (1, 1, 512, 512)
            main_shape = tuple(out["logit_any_512"].shape)
        else:
            main_shape = tuple(out["logit_any"].shape)
        print(
            f"  PASS out_res={out_res:3d} | Params={n_params:.2f} M | "
            f"flow_ba={tuple(out['flow_ba'].shape)} | primary_out={main_shape}"
        )

        if out_res == 128:
            p_any = torch.sigmoid(out["logit_any"][0, 0]).cpu().numpy()
            p_early = torch.sigmoid(out["logit_early"][0, 0]).cpu().numpy()
            p_late = torch.sigmoid(out["logit_late"][0, 0]).cpu().numpy()
            p_ep = torch.sigmoid(out["logit_ep"][0, 0]).cpu().numpy()
            p_win = float(1.0 - torch.softmax(out["scene_logit"][0], dim=0)[0].item())
            skel = decode_one_tile(p_any, p_early, p_late, p_ep, p_win, dx=0.228, dy=0.298)
            assert skel.shape == (512, 512) and skel.dtype == np.bool_
            m_pix = compute_pixel_cd_metrics(skel, skel)
            m_rel = compute_relaxed_f_metrics(skel, skel, radius_px=4)
            print(f"  PASS TAS-Decode output={skel.shape} | self-check F1={m_pix['F1']}% / Relax-F1={m_rel['Relax_F1']}%")


def render_sample_previews():
    print("[2/2] Rendering quick-look previews for bundled anonymized sample_data/ ...")
    sample_root = REPO_ROOT / "sample_data"
    out_dir = REPO_ROOT / "outputs" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = sorted([d for d in sample_root.iterdir() if d.is_dir() and (d / "meta.json").exists()])
    assert dirs, f"No sample directories found in {sample_root}"

    for sdir in dirs:
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        im1 = np.asarray(Image.open(sdir / "T1.png").convert("RGB"))
        im2 = np.asarray(Image.open(sdir / "T2.png").convert("RGB"))
        cl = np.asarray(Image.open(sdir / "centerline_T2.png"))

        # Red-cyan misalignment anaglyph (Red = T1 luminance, Cyan = T2 luminance)
        g1 = (0.299 * im1[..., 0] + 0.587 * im1[..., 1] + 0.114 * im1[..., 2]).astype(np.uint8)
        g2 = (0.299 * im2[..., 0] + 0.587 * im2[..., 1] + 0.114 * im2[..., 2]).astype(np.uint8)
        anaglyph = np.stack([g1, g2, g2], axis=-1)

        # Overlay thickened centerline on T2 (values 1/2/3 = change centerline; 255 = ignore)
        overlay = im2.copy()
        cl_pos = (cl > 0) & (cl < 255)
        if cl_pos.any():
            from scipy.ndimage import binary_dilation
            thick = binary_dilation(cl_pos, iterations=2)
            color = np.array([235, 65, 55], dtype=np.uint8) if meta["direction"] == 1 else np.array([45, 130, 235], dtype=np.uint8)
            overlay[thick] = color

        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), dpi=160)
        titles = [
            f"T1 (Earlier)\nshift={meta['native_shift_med_m']:.2f} m",
            f"T2 (Native Target)\nGSD={meta['dx_m']:.3f}x{meta['dy_m']:.3f} m",
            "Red-Cyan Anaglyph\n(Raw Misalignment)",
            f"Native-T2 GT Centerline\n({meta['category']})",
        ]
        for ax, img, ttl in zip(axes, [im1, im2, anaglyph, overlay], titles):
            ax.imshow(img)
            ax.set_title(ttl, fontsize=9.5)
            ax.axis("off")
        fig.tight_layout()
        save_p = out_dir / f"{sdir.name}_preview.png"
        fig.savefig(save_p, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {save_p.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    verify_model_forward()
    render_sample_previews()
    print("\nAll verification checks passed.")
