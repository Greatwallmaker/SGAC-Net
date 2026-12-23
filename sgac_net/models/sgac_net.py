"""SGAC-Net: Structure-Guided Alignment & Asymmetric Change Network.

A single, unified, end-to-end differentiable architecture for unaligned bitemporal
remote sensing change detection — completely eliminating external black-box matchers
(e.g., RoMaV2), multi-family ensembles, and ad-hoc MLP post-processors.

Three tightly coupled core modules:
  1. DS-Align (Dual-Scale Semantic-Structural Differentiable Alignment):
     - Stage A (32x32): Global dual-softmax mutual-nearest-neighbor correlation volume
       + 2-step Differentiable IRLS Weighted-Affine Solver (robust closed-form FP32 solve).
     - Stage B (32x32 -> 64x64): Local correlation + differentiable 8-DOF perspective
       homography & low-frequency residual flow head (handles ISPRS'25 ChangeRD warps).
     - Stage C (64x64): Structure- & orientation-guided fine local correlation cost volume
       predicting sub-pixel dense residual flow `flow_ba` + aleatoric flow log-sigma.
     - Works BOTH with GT flow supervision (WallUnalignedCD, WRCD-Unaligned) AND
       pure self-supervised bidirectional feature-cycle consistency (S2Looking).

  2. DA-Match (Direction-Asymmetric Shift-Tolerant Change Decoder):
     - Multi-scale LocalMatchBlock (+-16px / +-8px shift-tolerant correlation with
       explicit learnable Null-Unmatched State) + Bidirectional Cross-Temporal Attention
       at 32x32 + Season-Decoupled Flank Radiometric Contrast.
     - Explicit direction-asymmetric streams (`logit_early` / `logit_late`) fused into
       `logit_any`, plus auxiliary `logit_ep` (1D endpoints) and `scene_logit` (4-class gate).

  3. Dual-Mode Output Head:
     - `out_res=128` (1D linear centerlines: WallUnalignedCD, WRCD -> fed to zero-MLP TAS-Decode)
     - `out_res=512` (high-res skip refinement for 2D pixel masks: WRCD pixel & S2Looking)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def corr_volume_bilinear_ce(vol_logits: torch.Tensor, flow_target_512: torch.Tensor, valid: torch.Tensor, R: int, step_px: float) -> torch.Tensor:
    """Direct RAFT/LoFTR-style soft-bilinear cross-entropy loss on a (2R+1)^2 local correlation volume.

    Forces the alignment descriptor's correlation peak to lock sharply onto the exact sub-pixel true shift!
    """
    B, K, H, W = vol_logits.shape
    side = 2 * R + 1
    assert K == side * side
    fl = F.interpolate(flow_target_512.float(), size=(H, W), mode="bilinear", align_corners=False)
    vg = F.interpolate(valid.float(), size=(H, W), mode="area") > 0.5
    u = fl[:, 0] / step_px + float(R)  # [0, 2R]
    v = fl[:, 1] / step_px + float(R)
    in_r = (u >= 0.0) & (u <= side - 1.001) & (v >= 0.0) & (v <= side - 1.001) & vg[:, 0]
    if not in_r.any():
        return vol_logits.new_tensor(0.0, dtype=torch.float32)

    u = u.clamp(0.0, side - 1.001)
    v = v.clamp(0.0, side - 1.001)
    u0 = u.floor().long()
    v0 = v.floor().long()
    du = u - u0.float()
    dv = v - v0.float()

    logp = F.log_softmax(vol_logits.float(), dim=1)  # (B, K, H, W)
    idx00 = (v0 * side + u0).unsqueeze(1)
    idx01 = (v0 * side + (u0 + 1)).unsqueeze(1)
    idx10 = ((v0 + 1) * side + u0).unsqueeze(1)
    idx11 = ((v0 + 1) * side + (u0 + 1)).unsqueeze(1)

    ce = -(
        (1.0 - du) * (1.0 - dv) * logp.gather(1, idx00)[:, 0]
        + du * (1.0 - dv) * logp.gather(1, idx01)[:, 0]
        + (1.0 - du) * dv * logp.gather(1, idx10)[:, 0]
        + du * dv * logp.gather(1, idx11)[:, 0]
    )
    return (ce * in_r.float()).sum() / in_r.float().sum().clamp_min(1.0)


def warp_b_from_a(feat_a: torch.Tensor, flow_ba: torch.Tensor) -> torch.Tensor:
    """Warp `feat_a` (B, C, H, W) into native-B frame using 512px-scaled `flow_ba` (B, 2, hf, wf)."""
    B, _, H, W = feat_a.shape
    fl = F.interpolate(flow_ba.float(), size=(H, W), mode="bilinear", align_corners=False)
    ys = (torch.arange(H, device=feat_a.device, dtype=torch.float32) + 0.5) * (512.0 / H)
    xs = (torch.arange(W, device=feat_a.device, dtype=torch.float32) + 0.5) * (512.0 / W)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ax = gx[None] + fl[:, 0]
    ay = gy[None] + fl[:, 1]
    grid = torch.stack([ax / 256.0 - 1.0, ay / 256.0 - 1.0], dim=-1)
    out = F.grid_sample(feat_a.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.to(feat_a.dtype)


def perspective_corners_to_flow(delta_corners_512: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Convert 4-corner offsets (B, 4, 2) in 512px coords [TL, TR, BR, BL] into smooth exact homography flow (B, 2, size, size)."""
    B = delta_corners_512.shape[0]
    dev = delta_corners_512.device
    src = torch.tensor(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        device=dev, dtype=torch.float32,
    ).unsqueeze(0).expand(B, -1, -1)
    dst = src + delta_corners_512.float() / 256.0

    # Solve 8x8 linear system H * [x, y, 1]^T ~ [u, v, 1]^T with h33 = 1 (FP32, regularized)
    x, y = src[:, :, 0], src[:, :, 1]
    u, v = dst[:, :, 0], dst[:, :, 1]
    zeros = torch.zeros_like(x)
    ones = torch.ones_like(x)

    row1 = torch.stack([x, y, ones, zeros, zeros, zeros, -u * x, -u * y], dim=-1)
    row2 = torch.stack([zeros, zeros, zeros, x, y, ones, -v * x, -v * y], dim=-1)
    A = torch.cat([row1, row2], dim=1)  # (B, 8, 8)
    rhs = torch.cat([u, v], dim=1).unsqueeze(-1)  # (B, 8, 1)

    eye8 = torch.eye(8, device=dev, dtype=torch.float32).unsqueeze(0)
    # Regularize towards identity homography [1,0,0, 0,1,0, 0,0]
    h_id = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 8, 1)
    AtA = A.transpose(1, 2) @ A + 1e-4 * eye8
    Atb = A.transpose(1, 2) @ rhs + 1e-4 * h_id
    h = torch.linalg.solve(AtA, Atb).squeeze(-1)  # (B, 8)
    H = torch.cat([h, torch.ones((B, 1), device=dev, dtype=torch.float32)], dim=-1).view(B, 3, 3)

    coords = (torch.arange(size, device=dev, dtype=torch.float32) + 0.5) * (2.0 / size) - 1.0
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    ones_g = torch.ones_like(gx)
    pts = torch.stack([gx, gy, ones_g], dim=-1).view(1, size * size, 3).expand(B, -1, -1)
    warped = torch.bmm(pts, H.transpose(1, 2))
    denom = warped[:, :, 2:3].clamp(min=0.25)
    uv = warped[:, :, :2] / denom
    df = (uv - pts[:, :, :2]) * 256.0  # back to 512px displacement
    return df.view(B, size, size, 2).permute(0, 3, 1, 2).contiguous()


def radiometric_flank_features(rgb_b_128: torch.Tensor, rgb_ab_128: torch.Tensor) -> torch.Tensor:
    """Season-decoupled local contrast features (subtract 11x11 ~12m flank average)."""
    def _exg_lum(rgb):
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        exg = (2.0 * g - r - b) / (r + g + b + 0.08)
        lum_rel = lum - F.avg_pool2d(lum, 11, stride=1, padding=5)
        exg_rel = exg - F.avg_pool2d(exg, 11, stride=1, padding=5)
        return lum_rel, exg_rel

    lb, eb = _exg_lum(rgb_b_128)
    la, ea = _exg_lum(rgb_ab_128)
    return torch.cat([lb, eb, la, ea, lb - la, eb - ea, (lb - la).abs(), (eb - ea).abs()], dim=1)


class ConvGN(nn.Module):
    def __init__(self, ci: int, co: int, k: int = 3, s: int = 1, g: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, k, stride=s, padding=k // 2, bias=False),
            nn.GroupNorm(min(g, co), co),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ResGN(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.c1 = ConvGN(c, c, 3, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.c2 = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c), c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.c2(self.drop(self.c1(x))))


class LocalCorrVolume(nn.Module):
    """Fast shift-based local normalized cosine correlation volume with radius R -> (2R+1)^2 channels."""
    def __init__(self, radius: int = 3):
        super().__init__()
        self.r = radius
        self.offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]

    def forward(self, qb: torch.Tensor, ka: torch.Tensor) -> torch.Tensor:
        r = self.r
        qb_n = F.normalize(qb.float(), dim=1, eps=1e-5)
        ka_n = F.normalize(ka.float(), dim=1, eps=1e-5)
        ka_pad = F.pad(ka_n, (r, r, r, r), mode="constant", value=0.0)
        H, W = qb.shape[-2:]
        vols = []
        for dy, dx in self.offsets:
            y0, x0 = r + dy, r + dx
            patch = ka_pad[:, :, y0:y0 + H, x0:x0 + W]
            vols.append((qb_n * patch).sum(dim=1, keepdim=True))
        return torch.cat(vols, dim=1).to(qb.dtype)


class DualScaleStructAligner(nn.Module):
    """DS-Align: Dual-Scale Semantic-Structural Differentiable Alignment Module.

    Eliminates external RoMaV2 completely:
      1. 32x32 global dual-softmax mutual-NN correlation + 2-step differentiable IRLS affine solve
      2. 32x32 post-affine local correlation -> differentiable 8-DOF perspective + coarse residual flow
      3. 64x64 structure- & orientation-guided fine local correlation -> sub-pixel dense flow + log-sigma
    """
    def __init__(
        self,
        sem_dim: int = 128,
        f_dim: int = 64,
        max_persp_px: float = 48.0,
        max_fine_px: float = 20.0,
        align_stage: str = "abc",
        use_cyc_irls: bool = True,
    ):
        super().__init__()
        assert align_stage in ("a", "ab", "ac", "c", "abc")
        self.max_persp_px = max_persp_px
        self.max_fine_px = max_fine_px
        self.align_stage = align_stage
        self.use_cyc_irls = use_cyc_irls

        # Stage A: 32x32 ZERO-INIT residual alignment descriptor + Displacement-Volume Cycle-Weighted IRLS Affine
        self.desc32_res = nn.Sequential(
            ConvGN(sem_dim + 3, 128, 3, 1),
            ResGN(128),
            nn.Conv2d(128, sem_dim, 1, bias=False),
        )
        nn.init.zeros_(self.desc32_res[-1].weight)
        self.log_temp = nn.Parameter(torch.tensor(math.log(28.0)))
        self.r_global = 4  # +-4 cells at 32x32 = +-64px (~34m) unbiased displacement search!
        offs_g = [(dy, dx) for dy in range(-self.r_global, self.r_global + 1) for dx in range(-self.r_global, self.r_global + 1)]
        self.offs_g = offs_g
        self.register_buffer(
            "off_xy_g",
            torch.tensor([[dx * 16.0, dy * 16.0] for dy, dx in offs_g], dtype=torch.float32),
            persistent=False,
        )
        self.inlier_head = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.inlier_head[-1].weight)
        nn.init.constant_(self.inlier_head[-1].bias, 1.0)
        self.log_irls_sigma = nn.Parameter(torch.tensor(math.log(0.045)))  # ~11px in [-1,1] coords

        # Stage B: 32x32 post-affine local correlation (R=3 -> 49 ch) -> 8-DOF perspective + smooth residual
        self.corr32 = LocalCorrVolume(radius=3)
        self.stage_b_enc = nn.Sequential(
            ConvGN(49 + 64 + 64 + 2, 96, 3, 1),
            ResGN(96),
            ConvGN(96, 96, 3, 2),   # 16x16
            ResGN(96),
            ConvGN(96, 128, 3, 2),  # 8x8
            ResGN(128),
        )
        self.sem_compress = nn.Conv2d(sem_dim, 64, 1, bias=False)
        self.persp_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4, 128),
            nn.GELU(),
            nn.Linear(128, 8),
        )
        nn.init.zeros_(self.persp_head[-1].weight)
        nn.init.zeros_(self.persp_head[-1].bias)

        self.coarse_res_head = nn.Sequential(
            ConvGN(128, 64, 3, 1),
            nn.Conv2d(64, 2, 3, padding=1),
        )
        nn.init.zeros_(self.coarse_res_head[-1].weight)
        nn.init.zeros_(self.coarse_res_head[-1].bias)

        # Stage C: 64x64 ZERO-INIT residual fine correlation descriptor + RGB edge stem + structure/orientation correlation
        self.rgb_align64 = nn.Sequential(
            ConvGN(3, 24, 3, 2),   # 256 -> 128
            ConvGN(24, 32, 3, 2),  # 128 -> 64
            ResGN(32),
        )
        self.f64_res = nn.Sequential(
            ConvGN(f_dim + 32 + 3, 64, 3, 1),
            ResGN(64),
            nn.Conv2d(64, f_dim, 1, bias=False),
        )
        nn.init.zeros_(self.f64_res[-1].weight)
        self.log_temp64 = nn.Parameter(torch.tensor(math.log(24.0)))
        self.r_fine = 3  # +-3 cells at 64x64 = +-24px residual search
        offs_f = [(dy, dx) for dy in range(-self.r_fine, self.r_fine + 1) for dx in range(-self.r_fine, self.r_fine + 1)]
        self.offs_f = offs_f
        self.register_buffer(
            "off_xy_f",
            torch.tensor([[dx * 8.0, dy * 8.0] for dy, dx in offs_f], dtype=torch.float32),
            persistent=False,
        )
        self.struct64_proj = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # [struct, ori_x, ori_y] 128 -> 64
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.corr64 = LocalCorrVolume(radius=3)
        self.stage_c_net = nn.Sequential(
            ConvGN(49 + 49 + 2 + f_dim * 2 + 4, 96, 3, 1),
            ResGN(96),
            ResGN(96),
        )
        self.fine_flow_head = nn.Conv2d(96, 2, 3, padding=1)
        self.fine_logsig_head = nn.Conv2d(96, 1, 3, padding=1)
        nn.init.zeros_(self.fine_flow_head.weight)
        nn.init.zeros_(self.fine_flow_head.bias)

        # Fixed normalized 32x32 and 64x64 grids in [-1, 1]
        c32 = (torch.arange(32, dtype=torch.float32) + 0.5) * (2.0 / 32.0) - 1.0
        gy32, gx32 = torch.meshgrid(c32, c32, indexing="ij")
        self.register_buffer("grid32", torch.stack([gx32, gy32], dim=-1).view(1, 1024, 2), persistent=False)

        c64 = (torch.arange(64, dtype=torch.float32) + 0.5) * (2.0 / 64.0) - 1.0
        gy64, gx64 = torch.meshgrid(c64, c64, indexing="ij")
        self.register_buffer("grid64", torch.stack([gx64, gy64], dim=-1).view(1, 4096, 2), persistent=False)

    def _solve_weighted_affine(self, src_xy: torch.Tensor, dst_xy: torch.Tensor, w: torch.Tensor, lam: float = 2e-3):
        """Closed-form differentiable FP32 weighted regularized affine: dst ~ [src, 1] @ M (B, 3, 2)."""
        B, N, _ = src_xy.shape
        dev = src_xy.device
        ones = torch.ones((B, N, 1), device=dev, dtype=torch.float32)
        X = torch.cat([src_xy.float(), ones], dim=-1)  # (B, N, 3)
        Y = dst_xy.float()  # (B, N, 2)
        wn = (w.float() / (w.float().sum(dim=1, keepdim=True) + 1e-4)) * float(N)  # mean weight ~ 1
        Xw = X * wn.unsqueeze(-1)
        XtWX = torch.bmm(Xw.transpose(1, 2), X)  # (B, 3, 3)
        XtWY = torch.bmm(Xw.transpose(1, 2), Y)  # (B, 3, 2)

        eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)
        id_prior = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], device=dev, dtype=torch.float32).unsqueeze(0)
        # Scale regularization proportionally to N so identity prior has fixed strength
        reg = lam * float(N)
        M = torch.linalg.solve(XtWX + reg * eye3, XtWY + reg * id_prior)  # (B, 3, 2)
        return M

    def _local_disp_32(self, qb: torch.Tensor, ka: torch.Tensor, temp: torch.Tensor):
        """Unbiased +-64px local displacement volume soft-argmax at 32x32 -> exact (B, 2, 32, 32) in 512px."""
        R = self.r_global
        kp = F.pad(ka, (R, R, R, R), mode="constant", value=0.0)
        H, W = qb.shape[-2:]
        sims = [(qb * kp[:, :, R + dy:R + dy + H, R + dx:R + dx + W]).sum(dim=1, keepdim=True) for dy, dx in self.offs_g]
        vol = torch.cat(sims, dim=1)  # (B, 81, 32, 32)
        logits = vol * temp
        probs = F.softmax(logits, dim=1)
        disp = torch.einsum("bkhw,kc->bchw", probs, self.off_xy_g)
        peak = vol.max(dim=1).values
        ent = -(probs * probs.clamp_min(1e-7).log()).sum(dim=1) / math.log(len(self.offs_g))
        return disp, peak, ent, logits

    def forward(self, sem_a, sem_b, f_a, f_b, struct_a, struct_b, ori_a, ori_b, rgb_a=None, rgb_b=None):
        """All inputs native-frame:
        sem_*: (B, 128, 32, 32), f_*: (B, 64, 128, 128),
        struct_*: (B, 1, 256, 256) in [0,1], ori_*: (B, 2, 128, 128), rgb_*: (B, 3, 256, 256).
        Returns dict with flow_affine, flow_coarse, flow_ba, vol32_logits, vol64_logits, log_sigma.
        """
        B = sem_b.shape[0]
        sa32 = F.avg_pool2d(struct_a, 8)
        sb32 = F.avg_pool2d(struct_b, 8)
        oa32 = F.avg_pool2d(ori_a, 4)
        ob32 = F.avg_pool2d(ori_b, 4)

        # ---- Stage A: Unbiased +-64px Displacement Volume + Bidirectional Cycle-Weighted 2-Step IRLS Affine ----
        if self.align_stage == "c":
            flow_affine = torch.zeros((B, 2, 64, 64), device=sem_b.device, dtype=torch.float32)
            flow_coarse = flow_affine
            vol32_logits = torch.zeros((B, len(self.offs_g), 32, 32), device=sem_b.device, dtype=torch.float32)
            m_score = torch.ones((B, 1024), device=sem_b.device, dtype=torch.float32)
        else:
            qa = F.normalize((sem_a + self.desc32_res(torch.cat([sem_a, sa32, oa32], dim=1))).float(), dim=1, eps=1e-5)
            qb = F.normalize((sem_b + self.desc32_res(torch.cat([sem_b, sb32, ob32], dim=1))).float(), dim=1, eps=1e-5)

            temp = self.log_temp.exp().clamp(8.0, 45.0)
            disp_ba, sim_ba, ent_ba, vol32_logits = self._local_disp_32(qb, qa, temp)
            disp_ab, _, _, _ = self._local_disp_32(qa, qb, temp)

            # Bidirectional geometric cycle check: p_b -> p_a = p_b + disp_ba -> p_b' = p_a + disp_ab(p_a)
            grid32 = self.grid32.expand(B, -1, -1)  # (B, 1024, 2)
            g_a = grid32.view(B, 32, 32, 2) + disp_ba.permute(0, 2, 3, 1) / 256.0
            inb = ((g_a[..., 0].abs() < 0.96) & (g_a[..., 1].abs() < 0.96)).float()
            dab_at_a = F.grid_sample(disp_ab, g_a, mode="bilinear", padding_mode="zeros", align_corners=False)
            cyc_px = torch.linalg.vector_norm(disp_ba + dab_at_a, dim=1)  # (B, 32, 32)
            cyc_score = torch.exp(-cyc_px / 10.0) * inb

            dst_xy = grid32 + disp_ba.flatten(2).transpose(1, 2) / 256.0

            inlier_in = torch.stack([
                cyc_score,
                sim_ba.clamp_min(0.0),
                ent_ba,
                sb32[:, 0].float(),
            ], dim=1)
            if self.use_cyc_irls:
                w1 = torch.sigmoid(self.inlier_head(inlier_in)).flatten(1) * (cyc_score.detach() * sim_ba.detach().clamp_min(0.0).square() + 1e-4).flatten(1)
                # Step 1 Affine + Step 2 Cauchy-reweighted IRLS Affine
                M1 = self._solve_weighted_affine(grid32, dst_xy, w1, lam=2e-3)
                ones32 = torch.ones((B, 1024, 1), device=sem_b.device, dtype=torch.float32)
                pred1 = torch.bmm(torch.cat([grid32, ones32], dim=-1), M1)
                res1 = torch.linalg.vector_norm(pred1 - dst_xy, dim=-1)
                sig_r = self.log_irls_sigma.exp().clamp(0.015, 0.25)
                w2 = w1 / (1.0 + (res1 / sig_r).square())
                M2 = self._solve_weighted_affine(grid32, dst_xy, w2, lam=1.5e-3)
            else:
                # Uniform-weight single-step affine ablation (no cycle weighting, no IRLS reweighting)
                w_unif = inb.flatten(1) + 1e-3
                M2 = self._solve_weighted_affine(grid32, dst_xy, w_unif, lam=2e-3)

            grid64 = self.grid64.expand(B, -1, -1)
            ones64 = torch.ones((B, 4096, 1), device=sem_b.device, dtype=torch.float32)
            dst64 = torch.bmm(torch.cat([grid64, ones64], dim=-1), M2)
            flow_affine = ((dst64 - grid64) * 256.0).view(B, 64, 64, 2).permute(0, 3, 1, 2).contiguous()
            m_score = cyc_score.flatten(1)

            if self.align_stage == "a":
                zeros_ls = torch.zeros((B, 1, 64, 64), device=sem_b.device, dtype=torch.float32)
                zeros_v64 = torch.zeros((B, 49, 64, 64), device=sem_b.device, dtype=torch.float32)
                return {
                    "flow_affine": flow_affine,
                    "flow_coarse": flow_affine,
                    "flow_ba": flow_affine,
                    "vol32_logits": vol32_logits,
                    "vol64_logits": zeros_v64,
                    "log_sigma": zeros_ls,
                    "m_score_32": m_score.view(B, 1, 32, 32),
                }

            # ---- Stage B: Post-Affine Local Correlation -> 8-DOF Perspective + Smooth Coarse Residual ----
            if self.align_stage == "ac":
                flow_coarse = flow_affine
            else:
                qa_w = warp_b_from_a(qa, flow_affine)
                sa32_w = warp_b_from_a(sa32.float(), flow_affine)
                c32 = self.corr32(qb, qa_w)
                sb_c = self.sem_compress(sem_b)
                sa_c = warp_b_from_a(self.sem_compress(sem_a), flow_affine)
                hb = self.stage_b_enc(torch.cat([c32.to(sem_b.dtype), sb_c, sa_c, sb32, sa32_w.to(sem_b.dtype)], dim=1))

                delta_corners = torch.tanh(self.persp_head(hb)).view(B, 4, 2) * self.max_persp_px
                flow_persp = perspective_corners_to_flow(delta_corners, size=64)
                flow_res8 = torch.tanh(self.coarse_res_head(hb).float()) * 24.0
                flow_res64 = F.interpolate(flow_res8, size=(64, 64), mode="bilinear", align_corners=False)
                flow_coarse = flow_affine + flow_persp + flow_res64

            if self.align_stage == "ab":
                zeros_ls = torch.zeros((B, 1, 64, 64), device=sem_b.device, dtype=torch.float32)
                zeros_v64 = torch.zeros((B, 49, 64, 64), device=sem_b.device, dtype=torch.float32)
                return {
                    "flow_affine": flow_affine,
                    "flow_coarse": flow_coarse,
                    "flow_ba": flow_coarse,
                    "vol32_logits": vol32_logits,
                    "vol64_logits": zeros_v64,
                    "log_sigma": zeros_ls,
                    "m_score_32": m_score.view(B, 1, 32, 32),
                }

        # ---- Stage C: 64x64 RGB-Edge + Structure/Orientation Fine Correlation Volume + Explicit Soft-Argmax ----
        sa128 = F.avg_pool2d(struct_a, 2)
        sb128 = F.avg_pool2d(struct_b, 2)
        sa64_raw = F.avg_pool2d(sa128, 2)
        sb64_raw = F.avg_pool2d(sb128, 2)
        oa64 = F.avg_pool2d(ori_a, 2)
        ob64 = F.avg_pool2d(ori_b, 2)
        fa64_base = F.avg_pool2d(f_a, 2)
        fb64_base = F.avg_pool2d(f_b, 2)
        if rgb_a is not None and rgb_b is not None:
            ra64 = self.rgb_align64(rgb_a)
            rb64 = self.rgb_align64(rgb_b)
        else:
            ra64 = torch.zeros((B, 32, 64, 64), device=f_a.device, dtype=f_a.dtype)
            rb64 = torch.zeros_like(ra64)

        fa64 = fa64_base + self.f64_res(torch.cat([fa64_base, ra64, sa64_raw, oa64], dim=1))
        fb64 = fb64_base + self.f64_res(torch.cat([fb64_base, rb64, sb64_raw, ob64], dim=1))
        ga64 = self.struct64_proj(torch.cat([sa128, ori_a], dim=1))
        gb64 = self.struct64_proj(torch.cat([sb128, ori_b], dim=1))

        fa64_w = warp_b_from_a(fa64, flow_coarse)
        ga64_w = warp_b_from_a(ga64, flow_coarse)
        sa64_w = warp_b_from_a(sa64_raw, flow_coarse)

        c64_f = self.corr64(fb64, fa64_w)
        c64_s = self.corr64(gb64, ga64_w)
        temp64 = self.log_temp64.exp().clamp(8.0, 45.0)
        vol64_logits = (c64_f.float() + 0.35 * c64_s.float()) * temp64
        pr64 = F.softmax(vol64_logits, dim=1)
        disp64_soft = torch.einsum("bkhw,kc->bchw", pr64, self.off_xy_f)  # explicit +-24px residual!

        hc = self.stage_c_net(torch.cat([
            c64_f, c64_s, (disp64_soft / 24.0).to(fb64.dtype), fb64, fa64_w,
            sb64_raw, sa64_w, sb64_raw - sa64_w, (sb64_raw - sa64_w).abs(),
        ], dim=1))
        delta_fine = disp64_soft + torch.tanh(self.fine_flow_head(hc).float()) * self.max_fine_px
        log_sigma = self.fine_logsig_head(hc).float().clamp(-3.0, 3.0)
        flow_ba = flow_coarse + delta_fine

        return {
            "flow_affine": flow_affine,
            "flow_coarse": flow_coarse,
            "flow_ba": flow_ba,
            "vol32_logits": vol32_logits,
            "vol64_logits": vol64_logits,
            "log_sigma": log_sigma,
            "m_score_32": m_score.view(B, 1, 32, 32),
        }


class LocalMatchBlock(nn.Module):
    """Shift-tolerant local correlation with explicit learnable Null-Unmatched State."""
    def __init__(self, c: int, radius: int = 2, stride: int = 1, use_null: bool = True):
        super().__init__()
        self.use_null = use_null
        self.proj_q = nn.Conv2d(c, c, 1, bias=False)
        self.proj_k = nn.Conv2d(c, c, 1, bias=False)
        self.proj_v = nn.Conv2d(c, c, 1, bias=False)
        self.null_logit = nn.Parameter(torch.tensor(0.0))
        self.scale = (c ** -0.5) * 2.0
        self.offsets = [(dy * stride, dx * stride) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
        self.max_pad = radius * stride

    def forward(self, fb: torch.Tensor, fa: torch.Tensor):
        B, C, H, W = fb.shape
        q = F.normalize(self.proj_q(fb), dim=1, eps=1e-5)
        k = F.normalize(self.proj_k(fa), dim=1, eps=1e-5)
        v = self.proj_v(fa)
        p = self.max_pad
        k_pad = F.pad(k, (p, p, p, p), mode="replicate")
        v_pad = F.pad(v, (p, p, p, p), mode="replicate")

        scores, vals = [], []
        for dy, dx in self.offsets:
            y0, x0 = p + dy, p + dx
            kp = k_pad[:, :, y0:y0 + H, x0:x0 + W]
            vp = v_pad[:, :, y0:y0 + H, x0:x0 + W]
            scores.append((q * kp).sum(dim=1, keepdim=True) * self.scale * 4.0)
            vals.append(vp)

        max_sim = torch.cat(scores, dim=1).max(dim=1, keepdim=True).values / (self.scale * 4.0)
        if self.use_null:
            scores.append(self.null_logit.view(1, 1, 1, 1).expand(B, 1, H, W))
            attn = F.softmax(torch.cat(scores, dim=1), dim=1)
            unmatched = attn[:, -1:]
        else:
            attn = F.softmax(torch.cat(scores, dim=1), dim=1)
            unmatched = torch.zeros_like(max_sim)
        matched_v = sum(attn[:, i:i + 1] * vals[i] for i in range(len(vals)))
        return matched_v, unmatched, max_sim


class BiTemporalCrossBlock(nn.Module):
    """Bidirectional cross-temporal attention at 32x32 (B <-> A)."""
    def __init__(self, d: int = 192, heads: int = 6):
        super().__init__()
        self.nb1 = nn.LayerNorm(d)
        self.na1 = nn.LayerNorm(d)
        self.cross_b = nn.MultiheadAttention(d, heads, dropout=0.05, batch_first=True)
        self.cross_a = nn.MultiheadAttention(d, heads, dropout=0.05, batch_first=True)
        self.nb2 = nn.LayerNorm(d)
        self.na2 = nn.LayerNorm(d)
        self.ff_b = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.ff_a = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, tb, ta):
        nb, na = self.nb1(tb), self.na1(ta)
        b_out, _ = self.cross_b(nb, na, na, need_weights=False)
        a_out, _ = self.cross_a(na, nb, nb, need_weights=False)
        tb = tb + b_out
        ta = ta + a_out
        tb = tb + self.ff_b(self.nb2(tb))
        ta = ta + self.ff_a(self.na2(ta))
        return tb, ta


class SGACNet(nn.Module):
    """Unified Single-Model Closed-Loop Network: DS-Align + DA-Match + Dual-Mode Head."""
    def __init__(
        self,
        sem_dim: int = 128,
        f_dim: int = 64,
        out_res: int = 128,
        use_aligner: bool = True,
        max_persp_px: float = 48.0,
        max_fine_px: float = 20.0,
        align_stage: str = "abc",
        use_cyc_irls: bool = True,
        use_struct_guide: bool = True,
        ori_mode: str = "double_angle",
        use_local_match: bool = True,
        bidir_match: bool = True,
        use_null_state: bool = True,
        match_radius: int = 2,
        use_cross_attn: bool = True,
        use_dir_asym: bool = True,
        use_rad_film: bool = True,
        use_rad: bool = None,
        use_film: bool = None,
        plain_decoder: bool = False,
    ):
        super().__init__()
        assert out_res in (128, 512)
        assert ori_mode in ("double_angle", "wrapped_angle")
        self.out_res = out_res
        self.use_aligner = use_aligner
        self.use_struct_guide = use_struct_guide
        self.ori_mode = ori_mode
        self.use_local_match = use_local_match
        self.bidir_match = bidir_match
        self.use_cross_attn = use_cross_attn
        self.use_dir_asym = use_dir_asym
        self.use_rad_film = use_rad_film
        self.use_rad = use_rad_film if use_rad is None else use_rad
        self.use_film = use_rad_film if use_film is None else use_film
        self.plain_decoder = plain_decoder

        if use_aligner:
            self.aligner = DualScaleStructAligner(
                sem_dim=sem_dim, f_dim=f_dim,
                max_persp_px=max_persp_px, max_fine_px=max_fine_px,
                align_stage=align_stage, use_cyc_irls=use_cyc_irls,
            )

        # Identity-anchored soft flow gate (1.0 for GT-flow datasets, learned from small init for zero-GT-flow regimes!)
        self.flow_gate_logit = nn.Parameter(torch.tensor(4.0))

        if plain_decoder:
            # Exact SiamUNet pixel-difference decoder (for 2x2 factorial ablation: DS-Align ONLY without DA-Match)
            self.p_enc128 = nn.Sequential(ConvGN(f_dim + 3, 64, 3, 1), ResGN(64))
            self.p_enc64 = nn.Sequential(ConvGN(64, 96, 3, 2), ResGN(96))
            self.p_enc32 = nn.Sequential(ConvGN(96 + sem_dim, 160, 3, 2), ResGN(160))
            self.p_bot = nn.Sequential(ConvGN(160 * 3, 160, 3, 1), ResGN(160))
            self.p_dec64 = nn.Sequential(ConvGN(160 + 96 * 3, 96, 3, 1), ResGN(96))
            self.p_dec128 = nn.Sequential(ConvGN(96 + 64 * 3, 64, 3, 1), ResGN(64))
            self.p_head_any = nn.Conv2d(64, 1, 1)
            self.p_scene = nn.Sequential(nn.Linear(160 * 2, 64), nn.GELU(), nn.Linear(64, 4))
            if out_res == 512:
                self.p_up256 = nn.Sequential(ConvGN(64, 48, 3, 1), ResGN(48))
                self.p_up512 = nn.Sequential(ConvGN(48, 32, 3, 1), ResGN(32))
                self.p_head512 = nn.Conv2d(32, 1, 1)
            return

        # ---- DA-Match Encoder ----
        self.enc128 = nn.Sequential(
            ConvGN(f_dim + 1 + 2 + 3, 64, 3, 1),  # f(64)+struct(1)+ori(2)+rgb(3)=70
            ResGN(64),
        )
        self.enc64 = nn.Sequential(
            ConvGN(64, 96, 3, 2),
            ResGN(96),
        )
        self.enc32 = nn.Sequential(
            ConvGN(96 + sem_dim, 192, 3, 2),
            ResGN(192),
        )

        # Multi-scale Shift-Tolerant Local Matching with Null-Unmatched State
        self.match128 = LocalMatchBlock(64, radius=match_radius, stride=1, use_null=use_null_state)
        self.match64 = LocalMatchBlock(96, radius=match_radius, stride=1, use_null=use_null_state)

        # 32x32 Bidirectional Cross-Temporal Attention
        self.pos32 = nn.Parameter(torch.randn(1, 1024, 192) * 0.02)
        self.cross1 = BiTemporalCrossBlock(192, heads=6)
        self.cross2 = BiTemporalCrossBlock(192, heads=6)

        self.bot_fuse = nn.Sequential(
            ConvGN(192 * 4, 192, 3, 1),
            ResGN(192, drop=0.05),
        )

        # Scene 4-class gate + FiLM conditioning
        self.scene_head = nn.Sequential(
            nn.Linear(192 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 4),
        )
        self.film64 = nn.Linear(4, 128 * 2)
        self.film128 = nn.Linear(4, 96 * 2)

        # Top-down symmetric dual-path fusion decoder (32 -> 64 -> 128)
        # Strict superset of Siamese-UNet (e_b, e_a, |e_b-e_a|) + Bidirectional Shift-Tolerant LocalMatch (B->A appearance & A->B disappearance)!
        # 64: up(192) + e_b(96) + e_a(96) + |e_b-e_a|(96) + (e_b-m_a)(96) + (e_a-m_b)(96) + [unm/sim b2a & a2b](4) = 676
        self.dec64 = nn.Sequential(
            ConvGN(192 + 96 * 5 + 4, 128, 3, 1),
            ResGN(128, drop=0.05),
        )
        # 128: up(128) + e_b(64) + e_a(64) + |e_b-e_a|(64) + (e_b-m_a)(64) + (e_a-m_b)(64) + [unm/sim b2a & a2b](4) + struct_ctx(4) + rad_flank(8) = 464
        self.dec128 = nn.Sequential(
            ConvGN(128 + 64 * 5 + 4 + 4 + 8, 96, 3, 1),
            ResGN(96),
            ResGN(96),
        )

        # Direction-Asymmetric decoupled streams grounded in bidirectional matching duality:
        #   early_branch (A-only / disappeared / demolished) receives reverse unmatched cues (A -> B)
        #   late_branch  (B-only / newly built / reconstructed) receives forward unmatched cues (B -> A)
        self.early_branch = nn.Sequential(ConvGN(96 + 3, 48, 3, 1), ResGN(48))
        self.late_branch = nn.Sequential(ConvGN(96 + 3, 48, 3, 1), ResGN(48))
        self.head_early = nn.Conv2d(48, 1, 1)
        self.head_late = nn.Conv2d(48, 1, 1)
        self.any_fuse = nn.Sequential(ConvGN(96 + 48 + 48 + 4, 64, 3, 1), ResGN(64))
        self.head_any = nn.Conv2d(64, 1, 1)
        self.head_ep = nn.Sequential(ConvGN(64, 32, 3, 1), nn.Conv2d(32, 1, 1))

        # Optional high-resolution skip refinement (128 -> 256 -> 512) for crisp 2D pixel mask datasets
        if out_res == 512:
            self.hr_skip256 = ConvGN(3 + 3 + 3 + 2, 32, 3, 1)  # rgb_b, rgb_aw, |rgb_b-rgb_aw|, struct_b, struct_aw
            self.hr_up256 = nn.Sequential(ConvGN(64 + 96 + 32, 64, 3, 1), ResGN(64))
            self.hr_up512 = nn.Sequential(ConvGN(64, 32, 3, 1), ResGN(32))
            self.hr_head_early = nn.Conv2d(32, 1, 1)
            self.hr_head_late = nn.Conv2d(32, 1, 1)
            self.hr_head_any = nn.Conv2d(32, 1, 1)

    def forward(
        self,
        sem_a, sem_b, f_a, f_b, struct_a, struct_b, ori_a, ori_b, rgb_a, rgb_b,
        override_flow=None,
        detach_flow: bool = False,
    ):
        """Returns dict with change logits + alignment outputs (zero external RoMaV2!)."""
        if not self.use_struct_guide:
            struct_a = torch.zeros_like(struct_a)
            struct_b = torch.zeros_like(struct_b)
            ori_a = torch.zeros_like(ori_a)
            ori_b = torch.zeros_like(ori_b)
        elif self.ori_mode == "wrapped_angle":
            def _to_wrapped(o):
                two_th = torch.atan2(o[:, 1:2].float(), o[:, 0:1].float())
                th_01 = torch.remainder(two_th, 2.0 * math.pi) / (2.0 * math.pi)
                ch0 = (2.0 * th_01 - 1.0).to(o.dtype)
                return torch.cat([ch0, torch.zeros_like(ch0)], dim=1)
            ori_a = _to_wrapped(ori_a)
            ori_b = _to_wrapped(ori_b)

        align_out = None
        if override_flow is not None:
            flow_ba = override_flow
        elif self.use_aligner:
            align_out = self.aligner(sem_a, sem_b, f_a, f_b, struct_a, struct_b, ori_a, ori_b, rgb_a, rgb_b)
            raw_fl = align_out["flow_ba"].detach() if detach_flow else align_out["flow_ba"]
            flow_ba = torch.sigmoid(self.flow_gate_logit) * raw_fl
        else:
            B = sem_b.shape[0]
            flow_ba = torch.zeros((B, 2, 64, 64), device=sem_b.device, dtype=torch.float32)

        # Warp all A features into native-B frame using predicted `flow_ba`
        sem_aw = warp_b_from_a(sem_a, flow_ba)
        f_aw = warp_b_from_a(f_a, flow_ba)
        struct_aw = warp_b_from_a(struct_a, flow_ba)
        ori_aw = warp_b_from_a(ori_a, flow_ba)
        rgb_aw = warp_b_from_a(rgb_a, flow_ba)

        if self.plain_decoder:
            rb128 = F.avg_pool2d(rgb_b, 2)
            ra128 = F.avg_pool2d(rgb_aw, 2)
            e128_a = self.p_enc128(torch.cat([f_aw, ra128], dim=1))
            e128_b = self.p_enc128(torch.cat([f_b, rb128], dim=1))
            e64_a = self.p_enc64(e128_a)
            e64_b = self.p_enc64(e128_b)
            e32_a = self.p_enc32(torch.cat([e64_a, F.interpolate(sem_aw, size=(64, 64), mode="bilinear", align_corners=False)], dim=1))
            e32_b = self.p_enc32(torch.cat([e64_b, F.interpolate(sem_b, size=(64, 64), mode="bilinear", align_corners=False)], dim=1))
            bot = self.p_bot(torch.cat([e32_b, e32_a, (e32_b - e32_a).abs()], dim=1))
            scene_logit = self.p_scene(torch.cat([bot.mean(dim=(-2, -1)), bot.amax(dim=(-2, -1))], dim=1))
            d64 = self.p_dec64(torch.cat([F.interpolate(bot, size=(64, 64), mode="bilinear", align_corners=False), e64_b, e64_a, (e64_b - e64_a).abs()], dim=1))
            d128 = self.p_dec128(torch.cat([F.interpolate(d64, size=(128, 128), mode="bilinear", align_corners=False), e128_b, e128_a, (e128_b - e128_a).abs()], dim=1))
            logit_any_128 = self.p_head_any(d128)
            zeros128 = torch.zeros_like(logit_any_128)
            out = {
                "logit_early": zeros128,
                "logit_late": zeros128,
                "logit_any": logit_any_128,
                "logit_ep": zeros128,
                "scene_logit": scene_logit,
                "flow_ba": flow_ba,
            }
            if align_out is not None:
                out["align"] = align_out
            if self.out_res == 512:
                h256 = self.p_up256(F.interpolate(d128, size=(256, 256), mode="bilinear", align_corners=False))
                h512 = self.p_up512(F.interpolate(h256, size=(512, 512), mode="bilinear", align_corners=False))
                l512 = self.p_head512(h512)
                out["logit_any_512"] = l512
                out["logit_early_512"] = torch.zeros_like(l512)
                out["logit_late_512"] = torch.zeros_like(l512)
            return out

        sb128 = F.avg_pool2d(struct_b, 2)
        sa128 = F.avg_pool2d(struct_aw, 2)
        rb128 = F.avg_pool2d(rgb_b, 2)
        ra128 = F.avg_pool2d(rgb_aw, 2)

        # Shared Siamese spatial encoding
        e128_b = self.enc128(torch.cat([f_b, sb128, ori_b, rb128], dim=1))
        e128_a = self.enc128(torch.cat([f_aw, sa128, ori_aw, ra128], dim=1))

        e64_b = self.enc64(e128_b)
        e64_a = self.enc64(e128_a)

        e32_b = self.enc32(torch.cat([e64_b, F.interpolate(sem_b, size=(64, 64), mode="bilinear", align_corners=False)], dim=1))
        e32_a = self.enc32(torch.cat([e64_a, F.interpolate(sem_aw, size=(64, 64), mode="bilinear", align_corners=False)], dim=1))

        # 32x32 Bidirectional Cross-Temporal Attention
        B, C, _, _ = e32_b.shape
        if self.use_cross_attn:
            tb = e32_b.flatten(2).transpose(1, 2) + self.pos32
            ta = e32_a.flatten(2).transpose(1, 2) + self.pos32
            tb, ta = self.cross1(tb, ta)
            tb, ta = self.cross2(tb, ta)
            fb32 = tb.transpose(1, 2).view(B, C, 32, 32)
            fa32 = ta.transpose(1, 2).view(B, C, 32, 32)
        else:
            fb32, fa32 = e32_b, e32_a
        bot = self.bot_fuse(torch.cat([fb32, fa32, fb32 - fa32, (fb32 - fa32).abs()], dim=1))

        # Global scene gate + FiLM
        g_avg = bot.mean(dim=(-2, -1))
        g_max = bot.amax(dim=(-2, -1))
        scene_logit = self.scene_head(torch.cat([g_avg, g_max], dim=1))
        scene_prob = F.softmax(scene_logit.detach(), dim=1)

        # Bidirectional Shift-Tolerant Local Matching (B->A appearance & A->B disappearance) + Full Dual-Path Difference
        if self.use_local_match:
            m64_a, unm64_b2a, sim64_b2a = self.match64(e64_b, e64_a)
            if self.bidir_match:
                m64_b, unm64_a2b, sim64_a2b = self.match64(e64_a, e64_b)
                diff64_a2b = e64_a - m64_b
            else:
                diff64_a2b = torch.zeros_like(e64_a)
                unm64_a2b = torch.zeros_like(unm64_b2a)
                sim64_a2b = torch.zeros_like(sim64_b2a)
            diff64_b2a = e64_b - m64_a
        else:
            diff64_b2a = torch.zeros_like(e64_b)
            diff64_a2b = torch.zeros_like(e64_a)
            z64 = torch.zeros((B, 1, 64, 64), device=e64_b.device, dtype=e64_b.dtype)
            unm64_b2a = sim64_b2a = unm64_a2b = sim64_a2b = z64

        u64 = F.interpolate(bot, size=(64, 64), mode="bilinear", align_corners=False)
        d64 = self.dec64(torch.cat([
            u64, e64_b, e64_a, (e64_b - e64_a).abs(),
            diff64_b2a, diff64_a2b,
            unm64_b2a, sim64_b2a, unm64_a2b, sim64_a2b,
        ], dim=1))
        if self.use_film:
            g64, b64 = self.film64(scene_prob).chunk(2, dim=1)
            d64 = d64 * (1.0 + 0.3 * torch.tanh(g64[:, :, None, None])) + 0.3 * b64[:, :, None, None]

        if self.use_local_match:
            m128_a, unm128_b2a, sim128_b2a = self.match128(e128_b, e128_a)
            if self.bidir_match:
                m128_b, unm128_a2b, sim128_a2b = self.match128(e128_a, e128_b)
                diff128_a2b = e128_a - m128_b
            else:
                diff128_a2b = torch.zeros_like(e128_a)
                unm128_a2b = torch.zeros_like(unm128_b2a)
                sim128_a2b = torch.zeros_like(sim128_b2a)
            diff128_b2a = e128_b - m128_a
        else:
            diff128_b2a = torch.zeros_like(e128_b)
            diff128_a2b = torch.zeros_like(e128_a)
            z128 = torch.zeros((B, 1, 128, 128), device=e128_b.device, dtype=e128_b.dtype)
            unm128_b2a = sim128_b2a = unm128_a2b = sim128_a2b = z128

        if self.use_rad:
            rad = radiometric_flank_features(rb128, ra128)
        else:
            rad = torch.zeros((B, 8, 128, 128), device=e128_b.device, dtype=e128_b.dtype)

        s_ctx = torch.cat([sb128, sa128, sb128 - sa128, (sb128 - sa128).abs()], dim=1)
        u128 = F.interpolate(d64, size=(128, 128), mode="bilinear", align_corners=False)
        d128 = self.dec128(torch.cat([
            u128, e128_b, e128_a, (e128_b - e128_a).abs(),
            diff128_b2a, diff128_a2b,
            unm128_b2a, sim128_b2a, unm128_a2b, sim128_a2b,
            s_ctx, rad,
        ], dim=1))
        if self.use_film:
            g128, b128 = self.film128(scene_prob).chunk(2, dim=1)
            d128 = d128 * (1.0 + 0.3 * torch.tanh(g128[:, :, None, None])) + 0.3 * b128[:, :, None, None]

        # Physically-Grounded Direction-Asymmetric Decoupled Heads
        unm64_a2b_up = F.interpolate(unm64_a2b, size=(128, 128), mode="bilinear", align_corners=False)
        unm64_b2a_up = F.interpolate(unm64_b2a, size=(128, 128), mode="bilinear", align_corners=False)
        if self.use_dir_asym:
            fe = self.early_branch(torch.cat([d128, unm128_a2b, sim128_a2b, unm64_a2b_up], dim=1))
            fl = self.late_branch(torch.cat([d128, unm128_b2a, sim128_b2a, unm64_b2a_up], dim=1))
            logit_early_128 = self.head_early(fe)
            logit_late_128 = self.head_late(fl)
            pe_s = torch.sigmoid(logit_early_128)
            pl_s = torch.sigmoid(logit_late_128)
        else:
            fe = torch.zeros((B, 48, 128, 128), device=d128.device, dtype=d128.dtype)
            fl = torch.zeros((B, 48, 128, 128), device=d128.device, dtype=d128.dtype)
            logit_early_128 = torch.zeros((B, 1, 128, 128), device=d128.device, dtype=d128.dtype)
            logit_late_128 = torch.zeros((B, 1, 128, 128), device=d128.device, dtype=d128.dtype)
            pe_s = torch.zeros_like(logit_early_128)
            pl_s = torch.zeros_like(logit_late_128)

        f_any = self.any_fuse(torch.cat([
            d128, fe, fl, pe_s, pl_s, unm128_a2b, unm128_b2a,
        ], dim=1))
        logit_any_128 = self.head_any(f_any)
        logit_ep_128 = self.head_ep(f_any)

        out = {
            "logit_early": logit_early_128,
            "logit_late": logit_late_128,
            "logit_any": logit_any_128,
            "logit_ep": logit_ep_128,
            "scene_logit": scene_logit,
            "flow_ba": flow_ba,
        }
        if align_out is not None:
            out["align"] = align_out

        if self.out_res == 512:
            s256 = self.hr_skip256(torch.cat([rgb_b, rgb_aw, (rgb_b - rgb_aw).abs(), struct_b, struct_aw], dim=1))
            u256 = F.interpolate(torch.cat([f_any, d128], dim=1), size=(256, 256), mode="bilinear", align_corners=False)
            h256 = self.hr_up256(torch.cat([u256, s256], dim=1))
            h512 = self.hr_up512(F.interpolate(h256, size=(512, 512), mode="bilinear", align_corners=False))
            out["logit_early_512"] = self.hr_head_early(h512)
            out["logit_late_512"] = self.hr_head_late(h512)
            out["logit_any_512"] = self.hr_head_any(h512)

        return out
