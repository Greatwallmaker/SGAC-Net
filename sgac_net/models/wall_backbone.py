"""Stage 1: Leak-Free Single-Date Native Great Wall Encoder (Pure Official DINOv3 ViT-L/16 SAT-493M).

Zero Great Wall pretraining leakage: initializes strictly from official Meta DINOv3 SAT-493M
(`dinov3-vitl16-pretrain-sat493m`), unfreezing only the top 6 ViT blocks (18..23) + lightweight
multi-scale FPN & high-res RGB edge stem, trained strictly on WallUnalignedCD `train` native views.

Outputs per 512x512 native RGB view:
  - `sem`:        (B, 128, 32, 32)  multi-layer DINOv3 semantic embedding (layers 6, 12, 18, 24)
  - `f`:          (B, 64, 128, 128) high-resolution fused wall/terrain feature map
  - `wall_logit`: (B, 1, 256, 256)  single-date native Great Wall mask logit
  - `orient_xy`:  (B, 2, 128, 128)  predicted unit wall tangent orientation (cos 2theta, sin 2theta)
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


class ConvGNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, g: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, stride=s, padding=k // 2, bias=False),
            nn.GroupNorm(min(g, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ResBlockGN(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.b1 = ConvGNAct(c, c, 3, 1)
        self.b2 = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c), c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.b2(self.b1(x)))


class DINOv3WallEncoder(nn.Module):
    def __init__(
        self,
        dinov3_dir: str,
        hfdeps_dir: str = None,
        unfreeze_last_n: int = 6,
        sem_dim: int = 128,
        feat_dim: int = 64,
        tap_layers=(6, 12, 18, 24),
    ):
        super().__init__()
        if hfdeps_dir and hfdeps_dir not in sys.path:
            sys.path.insert(0, hfdeps_dir)
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(dinov3_dir, local_files_only=Path(dinov3_dir).exists())
        cfg = self.backbone.config
        self.hidden_size = int(cfg.hidden_size)
        self.patch_size = int(cfg.patch_size)
        self.n_prefix = 1 + int(getattr(cfg, "num_register_tokens", 4))
        self.tap_layers = tuple(tap_layers)

        # Freeze entire ViT first, then unfreeze only top `unfreeze_last_n` blocks + final norm
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            inner = getattr(self.backbone, "model", None)
            layers = getattr(self.backbone, "layer", None)
            if layers is None:
                layers = getattr(getattr(self.backbone, "encoder", None), "layer", None)
            if layers is None and inner is not None:
                layers = getattr(inner, "layer", None)
                if layers is None:
                    layers = getattr(getattr(inner, "encoder", None), "layer", None)
            assert layers is not None, "Could not locate transformer layers on DINOv3ViTModel"
            n_tot = len(layers)
            for blk in layers[max(0, n_tot - unfreeze_last_n):]:
                for p in blk.parameters():
                    p.requires_grad = True
            for container in (self.backbone, inner):
                if container is None:
                    continue
                for attr in ("norm", "layernorm"):
                    mod = getattr(container, attr, None)
                    if mod is not None:
                        for p in mod.parameters():
                            p.requires_grad = True

        # Multi-layer 32x32 DINOv3 fusion -> `sem` (128x32x32)
        self.layer_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.hidden_size, 128, 1, bias=False),
                nn.GroupNorm(8, 128),
                nn.GELU(),
            )
            for _ in self.tap_layers
        ])
        self.sem_fuse = nn.Sequential(
            ConvGNAct(128 * len(self.tap_layers), sem_dim, 3, 1),
            ResBlockGN(sem_dim),
        )

        # Lightweight high-resolution native RGB stem (512 -> 256 -> 128) for sub-meter crisp wall edges
        self.stem256 = nn.Sequential(
            ConvGNAct(3, 32, 3, s=2),  # 256x256
            ResBlockGN(32),
        )
        self.stem128 = nn.Sequential(
            ConvGNAct(32, 64, 3, s=2),  # 128x128
            ResBlockGN(64),
        )

        # Top-down FPN decoder: 32 -> 64 -> 128 (`f`) -> 256 (`wall_logit`)
        self.up64 = nn.Sequential(
            ConvGNAct(sem_dim, 96, 3, 1),
            ResBlockGN(96),
        )
        self.fuse128 = nn.Sequential(
            ConvGNAct(96 + 64, feat_dim, 3, 1),
            ResBlockGN(feat_dim),
        )
        self.fuse256 = nn.Sequential(
            ConvGNAct(feat_dim + 32, 48, 3, 1),
            ResBlockGN(48),
        )
        self.wall_head = nn.Conv2d(48, 1, 1)
        self.orient_head = nn.Sequential(
            ConvGNAct(feat_dim, 32, 3, 1),
            nn.Conv2d(32, 2, 1),
        )

        self.register_buffer("mean", torch.tensor(SAT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(SAT_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb_01: torch.Tensor):
        """rgb_01: (B, 3, 512, 512) float tensor in [0, 1]."""
        B, _, H, W = rgb_01.shape
        x_norm = (rgb_01 - self.mean) / self.std
        out = self.backbone(pixel_values=x_norm, output_hidden_states=True)
        gh, gw = H // self.patch_size, W // self.patch_size
        n_spatial = gh * gw

        last_idx = len(out.hidden_states) - 1
        taps = []
        for idx, proj in zip(self.tap_layers, self.layer_projs):
            # transformers >= 4.57 sets tie_last_hidden_states=False so hidden_states[-1]
            # omits the final LayerNorm; use out.last_hidden_state for exact checkpoint parity.
            hs = out.last_hidden_state if idx == last_idx else out.hidden_states[idx]
            tok = hs[:, self.n_prefix:self.n_prefix + n_spatial, :]
            fmap = tok.transpose(1, 2).contiguous().view(B, self.hidden_size, gh, gw)
            taps.append(proj(fmap))
        sem = self.sem_fuse(torch.cat(taps, dim=1))  # (B, 128, 32, 32)

        s256 = self.stem256(x_norm)   # (B, 32, 256, 256)
        s128 = self.stem128(s256)     # (B, 64, 128, 128)

        d64 = self.up64(F.interpolate(sem, scale_factor=2.0, mode="bilinear", align_corners=False))
        d128 = F.interpolate(d64, size=s128.shape[-2:], mode="bilinear", align_corners=False)
        f = self.fuse128(torch.cat([d128, s128], dim=1))  # (B, 64, 128, 128)

        d256 = F.interpolate(f, size=s256.shape[-2:], mode="bilinear", align_corners=False)
        h256 = self.fuse256(torch.cat([d256, s256], dim=1))
        wall_logit = self.wall_head(h256)                 # (B, 1, 256, 256)
        orient_raw = self.orient_head(f)                  # (B, 2, 128, 128)
        orient_xy = F.normalize(orient_raw, dim=1, eps=1e-5)

        return {
            "sem": sem,
            "f": f,
            "wall_logit": wall_logit,
            "orient_xy": orient_xy,
        }
