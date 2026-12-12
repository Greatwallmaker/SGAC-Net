"""Standalone Single-GPU Complexity, FP32 GFLOPs, BF16 Latency, and Peak VRAM Profiler for SGAC-Net.

Profiles:
  - SGAC-Net trainable alignment + matching + decoding head (out_res=128 -> 9.33 M; out_res=512 -> 9.55 M)
  - Optional full end-to-end SGAC-Net with frozen DINOv3 ViT-L/16 encoder (`--dinov3-dir`)

Usage:
  python tools/benchmark_efficiency.py --out-res 128
  python tools/benchmark_efficiency.py --out-res 512
  python tools/benchmark_efficiency.py --out-res 128 --dinov3-dir /path/to/dinov3-vitl16-pretrain-sat493m
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sgac_net.models import DINOv3WallEncoder, SGACNet  # noqa: E402


class EndToEndSGACWrapper(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        b = im1.shape[0]
        enc = self.encoder(torch.cat([im1, im2], dim=0))
        sa = torch.sigmoid(enc["wall_logit"][:b])
        sb = torch.sigmoid(enc["wall_logit"][b:])
        ra = F.avg_pool2d(im1, 2)
        rb = F.avg_pool2d(im2, 2)
        return self.decoder(
            enc["sem"][:b], enc["sem"][b:],
            enc["f"][:b], enc["f"][b:],
            sa, sb,
            enc["orient_xy"][:b], enc["orient_xy"][b:],
            ra, rb,
        )


def measure_gflops(fn) -> float | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fcm:
            fn()
        return round(fcm.get_total_flops() / 1e9, 2)
    except Exception as exc:
        print(f"[Warn] FlopCounterMode unavailable: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Profile SGAC-Net parameters, GFLOPs, latency, and VRAM.")
    parser.add_argument("--out-res", type=int, default=128, choices=[128, 512])
    parser.add_argument("--dinov3-dir", type=str, default=None, help="Optional local path to DINOv3 ViT-L/16 weights.")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if args.precision == "bf16":
        use_bf16 = device.type == "cuda"
    elif args.precision == "fp32":
        use_bf16 = False
    else:
        use_bf16 = device.type == "cuda" and torch_ver >= (2, 2) and torch.cuda.is_bf16_supported()

    dec = SGACNet(out_res=args.out_res, bidir_match=True).to(device).eval()
    dec_params = sum(p.numel() for p in dec.parameters()) / 1e6

    if args.dinov3_dir:
        enc = DINOv3WallEncoder(dinov3_dir=args.dinov3_dir, unfreeze_last_n=0).to(device).eval()
        model = EndToEndSGACWrapper(enc, dec).to(device).eval()
        tot_params = sum(p.numel() for p in model.parameters()) / 1e6
        x1 = torch.randn(1, 3, 512, 512, device=device)
        x2 = torch.randn(1, 3, 512, 512, device=device)
        run_fp32 = lambda: model(x1.float(), x2.float())
        run_inf = lambda: model(x1, x2)
        tag = f"SGAC-Net End-to-End (DINOv3 ViT-L/16 + out_res={args.out_res})"
    else:
        tot_params = dec_params
        sem = torch.randn(1, 128, 32, 32, device=device)
        feat = torch.randn(1, 64, 128, 128, device=device)
        wall = torch.sigmoid(torch.randn(1, 1, 256, 256, device=device))
        ori = F.normalize(torch.randn(1, 2, 128, 128, device=device), dim=1)
        rgb = torch.rand(1, 3, 256, 256, device=device)
        run_fp32 = lambda: dec(sem, sem, feat, feat, wall, wall, ori, ori, rgb, rgb)
        run_inf = run_fp32
        tag = f"SGAC-Net Decoder + DS-Align + DA-Match (out_res={args.out_res})"

    gflops = measure_gflops(run_fp32)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for _ in range(args.warmup):
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = run_inf()
            else:
                _ = run_inf()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = run_inf()
            else:
                _ = run_inf()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / args.iters
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0

    print(f"=== {tag} ===")
    print(f"Device          : {device}")
    print(f"Total Params    : {tot_params:.2f} M (Trainable SGAC head: {dec_params:.2f} M)")
    print(f"FP32 GFLOPs     : {gflops}")
    print(f"Latency         : {ms:.2f} ms/pair ({1000.0 / max(ms, 1e-6):.2f} pairs/s)")
    if device.type == "cuda":
        print(f"Peak VRAM       : {vram_gb:.2f} GB")


if __name__ == "__main__":
    main()
