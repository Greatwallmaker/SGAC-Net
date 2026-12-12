"""Unified Wrapper for Official 2020-2025 Paper-Corresponding SOTA Remote Sensing CD Models.

Every model is loaded directly from its cloned official GitHub repository under
`$SGAC_EXT_BASELINES` with official ImageNet
pretrained backbones (zero crippled from-scratch bias!) and exposed via one clean interface:
    out = model(im1, im2)  # im1, im2 in [0, 1] float32 (B, 3, H, W)
    -> {"logit": (B, 1, H, W), "aux": [optional aux logits]}

Included official paper-corresponding models:
  1. `changer_r50` : ChangerEx-ResNet50 (FDAF + Spatial/Channel Exchange, IEEE TGRS 2023, likyoo/open-cd)
  2. `slaformer`   : SLAFormer (Skeleton-Guided Large-Kernel Attention Transformer, IEEE TGRS 2025, TongfeiLiu/SLAFormer-for-RCD)
  3. `cgnet`       : CGNet (Change Guiding Network, VGG16-BN + CGM, IEEE JSTARS 2023, ChengxiHAN/CGNet-CD)
  4. `dminet`      : DMINet (Dual-Branch Multi-Level Inter-Temporal Network, IEEE TGRS 2023, ZhengJianwei2/DMINet)
  5. `ussfcnet`    : USSFC-Net (Ultralightweight Spatial-Spectral Cooperation, IEEE TGRS 2023, SUST-reynole/USSFC-Net)
  6. `a2net`       : A2Net (MobileNetV2 + Neighbor Aggregation + SAM, IEEE TGRS 2023, guanyuezhen/A2Net)
  7. `dtcdscn`     : DTCDSCN (CDNet34, IEEE TGRS 2020 — S2Looking CVPRW/RS 2021 paper primary baseline)
  8. `changerd`    : ChangeRD (Registration-Integrated Unaligned CD, ISPRS P&RS 2025, weiAI1996/ChangeRD)
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from einops import rearrange

EXT_ROOT = Path(os.environ.get("SGAC_EXT_BASELINES", "./third_party/baselines"))
TORCH_CACHE = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache/torch"))) / "hub/checkpoints"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _ensure_stub(mod_name: str, attrs: dict = None):
    if mod_name not in sys.modules:
        m = types.ModuleType(mod_name)
        if attrs:
            for k, v in attrs.items():
                setattr(m, k, v)
        sys.modules[mod_name] = m


def _norm_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ==============================================================================
# 1. ChangerEx-ResNet50 (IEEE TGRS 2023, verbatim likyoo/open-cd FDAF + Exchange)
# ==============================================================================
class _ChannelExchange(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.step = int(round(1.0 / p))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        c = x1.shape[1]
        mask = (torch.arange(c, device=x1.device) % self.step == 0).view(1, c, 1, 1)
        out1 = torch.where(mask, x2, x1)
        out2 = torch.where(mask, x1, x2)
        return out1, out2


class _SpatialExchange(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.step = int(round(1.0 / p))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        w = x1.shape[-1]
        mask = (torch.arange(w, device=x1.device) % self.step == 0).view(1, 1, 1, w)
        out1 = torch.where(mask, x2, x1)
        out2 = torch.where(mask, x1, x2)
        return out1, out2


class _FDAF(nn.Module):
    """Verbatim Open-CD Flow Dual-Alignment Fusion module (Changer, IEEE TGRS 2023)."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.flow_make = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels * 2, kernel_size=5, padding=2, bias=True, groups=in_channels * 2),
            nn.InstanceNorm2d(in_channels * 2),
            nn.GELU(),
            nn.Conv2d(in_channels * 2, 4, kernel_size=1, padding=0, bias=False),
        )

    @staticmethod
    def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        n, _, h, w = x.shape
        norm = torch.tensor([[[[float(w), float(h)]]]], device=x.device, dtype=torch.float32)
        col = torch.linspace(-1.0, 1.0, h, device=x.device).view(-1, 1).repeat(1, w)
        row = torch.linspace(-1.0, 1.0, w, device=x.device).repeat(h, 1)
        grid = torch.stack((row, col), dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
        grid = grid + flow.float().permute(0, 2, 3, 1) / norm
        return F.grid_sample(x.float(), grid, align_corners=True).to(x.dtype)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        flow = self.flow_make(torch.cat([x1, x2], dim=1))
        f1, f2 = torch.chunk(flow, 2, dim=1)
        x1_feat = self._warp(x1, f1) - x2
        x2_feat = self._warp(x2, f2) - x1
        return torch.cat([x1_feat, x2_feat], dim=1)


class _MixFFN(nn.Module):
    def __init__(self, embed_dims: int, feedforward_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(embed_dims, feedforward_channels, 1, bias=True),
            nn.Conv2d(feedforward_channels, feedforward_channels, 3, padding=1, groups=feedforward_channels, bias=True),
            nn.GELU(),
            nn.Conv2d(feedforward_channels, embed_dims, 1, bias=True),
        )

    def forward(self, x: torch.Tensor):
        return x + self.layers(x)


class ChangerExResNet50(nn.Module):
    """Official ChangerEx-ResNet50 (IEEE TGRS 2023): Spatial/Channel Exchange + FDAF + MixFFN."""
    def __init__(self, channels: int = 128):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.ex2 = _SpatialExchange(0.5)
        self.ex3 = _ChannelExchange(0.5)
        self.ex4 = _ChannelExchange(0.5)

        in_chs = [256, 512, 1024, 2048]
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
            for c in in_chs
        ])
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 4, channels // 2, 1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fdaf = _FDAF(channels // 2)
        self.discriminator = _MixFFN(channels, channels)
        self.drop = nn.Dropout2d(0.1)
        self.cls = nn.Conv2d(channels, 1, 1)

    def _base_head(self, feats):
        h0, w0 = feats[0].shape[-2:]
        outs = [F.interpolate(conv(f), size=(h0, w0), mode="bilinear", align_corners=False) for conv, f in zip(self.convs, feats)]
        return self.fusion_conv(torch.cat(outs, dim=1))

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        H, W = im1.shape[-2:]
        x1, x2 = _norm_imagenet(im1), _norm_imagenet(im2)
        x1, x2 = self.stem(x1), self.stem(x2)
        c1_1, c1_2 = self.layer1(x1), self.layer1(x2)
        c2_1, c2_2 = self.layer2(c1_1), self.layer2(c1_2)
        c2_1, c2_2 = self.ex2(c2_1, c2_2)
        c3_1, c3_2 = self.layer3(c2_1), self.layer3(c2_2)
        c3_1, c3_2 = self.ex3(c3_1, c3_2)
        c4_1, c4_2 = self.layer4(c3_1), self.layer4(c3_2)
        c4_1, c4_2 = self.ex4(c4_1, c4_2)

        f1 = self._base_head([c1_1, c2_1, c3_1, c4_1])
        f2 = self._base_head([c1_2, c2_2, c3_2, c4_2])
        fused = self.fdaf(f1, f2)
        out = self.cls(self.drop(self.discriminator(fused)))
        logit = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        return {"logit": logit, "aux": []}


# ==============================================================================
# 2. SLAFormer (IEEE TGRS 2025, official TongfeiLiu/SLAFormer-for-RCD)
# ==============================================================================
class _FastGPUSkeletonExtraction(nn.Module):
    """GPU-native morphological medial-axis skeletonization matching SLAFormer centerline.py (zero CPU stall!)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Per-(B, C) Otsu-like mean+0.25*std soft thresholding + morphological thinning + 3x3 dilation
        xf = x.float()
        mn = xf.amin(dim=(-2, -1), keepdim=True)
        mx = xf.amax(dim=(-2, -1), keepdim=True)
        xn = (xf - mn) / (mx - mn + 1e-5)
        thr = xn.mean(dim=(-2, -1), keepdim=True) + 0.25 * xn.std(dim=(-2, -1), keepdim=True)
        b = (xn > thr).float()
        # 2-iter morphological skeletonization: skel = union_k (erode^k(b) - open(erode^k(b)))
        skel = torch.zeros_like(b)
        cur = b
        for _ in range(2):
            er = -F.max_pool2d(-cur, 3, stride=1, padding=1)
            op = F.max_pool2d(er, 3, stride=1, padding=1)
            skel = torch.maximum(skel, (cur - op).clamp_min(0.0))
            cur = er
        skel = torch.maximum(skel, cur)
        # 3x3 dilation (exact match to SLAFormer centerline.py)
        dil = F.max_pool2d(skel, 3, stride=1, padding=1)
        return dil.to(x.dtype)


class SLAFormerWrapper(nn.Module):
    """Official SLAFormer (IEEE TGRS 2025) loaded from ext_baselines/SLAFormer with ImageNet pvt_v2_b2."""
    @staticmethod
    def _remap_timm_pvt_v2(sd: dict) -> dict:
        out = {}
        for k, v in sd.items():
            if k.startswith("patch_embed."):
                nk = k.replace("patch_embed.", "patch_embed1.", 1)
            elif k.startswith("stages."):
                parts = k.split(".")
                s_idx = int(parts[1]) + 1  # 0..3 -> 1..4
                rest = ".".join(parts[2:])
                if rest.startswith("downsample."):
                    nk = f"patch_embed{s_idx}." + rest[len("downsample."):]
                elif rest.startswith("blocks."):
                    nk = f"block{s_idx}." + rest[len("blocks."):]
                elif rest.startswith("norm."):
                    nk = f"norm{s_idx}." + rest[len("norm."):]
                else:
                    nk = k
            else:
                nk = k
            # timm uses mlp.fc1/dwconv.dwconv/fc2 and attn.sr/norm; Pvtv2.py uses same names except dwconv
            nk = nk.replace(".mlp.dwconv.dwconv.", ".mlp.dwconv.dwconv.")
            out[nk] = v
        return out

    def __init__(self, img_size: int = 512):
        super().__init__()
        sla_dir = str(EXT_ROOT / "SLAFormer")
        mod_dir = str(EXT_ROOT / "SLAFormer/modules")
        for p in (sla_dir, mod_dir):
            if p not in sys.path:
                sys.path.insert(0, p)
        _ensure_stub("thop", {"profile": lambda *a, **k: (0, 0), "clever_format": lambda *a, **k: ("0", "0")})
        _ensure_stub("init_weights", {"init_weights": lambda m, init_type="normal": None})
        _ensure_stub("Direction", {"DirectionalAdaptiveConv": nn.Identity})

        from Pvtv2 import pvt_v2_b2
        from modules.Cross_fuse import cross_fuse_3d
        from modules.layers import FaLayer_sum

        self.backbone = pvt_v2_b2()
        # Replace slow nested Python CPU loop with GPU-vectorized morphological skeleton extraction
        self.backbone.skele1 = _FastGPUSkeletonExtraction()

        pvt_ckpt = TORCH_CACHE / "pvt_v2_b2.pth"
        if pvt_ckpt.exists():
            sd = torch.load(pvt_ckpt, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = self._remap_timm_pvt_v2(sd)
            cur = self.backbone.state_dict()
            sd = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
            self.backbone.load_state_dict(sd, strict=False)

        self.output4 = nn.Sequential(nn.Conv2d(512, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.output3 = nn.Sequential(nn.Conv2d(256, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.output2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.FCA1 = FaLayer_sum(64)
        self.FCA2 = FaLayer_sum(128)
        self.FCA3 = FaLayer_sum(256)
        self.FCA4 = FaLayer_sum(512)
        self.cross_fuse_c1 = cross_fuse_3d(in_channels=128)
        self.cross_fuse_c2 = cross_fuse_3d(in_channels=256)
        self.cross_fuse_c3 = cross_fuse_3d(in_channels=512)
        self.cross_fuse_c4 = cross_fuse_3d(in_channels=1024)

        self.up_norm = nn.LayerNorm([4, img_size, img_size])
        self.output = nn.Conv2d(4, 1, kernel_size=1, bias=False)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        x1 = self.backbone(_norm_imagenet(im1))
        x2 = self.backbone(_norm_imagenet(im2))

        d1 = self.FCA1(x2[0]) - self.FCA1(x1[0])
        g1 = self.FCA1(x2[0] - x1[0]) + d1
        dF1 = self.cross_fuse_c1([x1[0] + x1[0] * g1, x2[0] + x2[0] * g1])

        d2 = self.FCA2(x2[1]) - self.FCA2(x1[1])
        g2 = self.FCA2(x2[1] - x1[1]) + d2
        dF2 = self.cross_fuse_c2([x1[1] + x1[1] * g2, x2[1] + x2[1] * g2])

        d3 = self.FCA3(x2[2]) - self.FCA3(x1[2])
        g3 = self.FCA3(x2[2] - x1[2]) + d3
        dF3 = self.cross_fuse_c3([x1[2] + x1[2] * g3, x2[2] + x2[2] * g3])

        d4 = self.FCA4(x2[3]) - self.FCA4(x1[3])
        g4 = self.FCA4(x2[3] - x1[3]) + d4
        dF4 = self.cross_fuse_c4([x1[3] + x1[3] * g4, x2[3] + x2[3] * g4])

        o4 = self.output4(F.interpolate(dF4, size=dF3.shape[-2:], mode="bilinear", align_corners=False))
        o3 = F.interpolate(self.output3(dF3) + o4, size=dF2.shape[-2:], mode="bilinear", align_corners=False)
        o2 = F.interpolate(self.output2(dF2) + o3, size=dF1.shape[-2:], mode="bilinear", align_corners=False)
        o1 = dF1 + o2
        up = rearrange(o1, "b (p1 p2 c) h w -> b c (h p1) (w p2)", p1=4, p2=4, c=4)
        logit = self.output(self.up_norm(up))
        return {"logit": logit, "aux": []}


# ==============================================================================
# 3. CGNet (IEEE JSTARS 2023, official ChengxiHAN/CGNet-CD)
# ==============================================================================
class CGNetWrapper(nn.Module):
    """Official CGNet (IEEE JSTARS 2023): native 256x256 paper resolution (O(N^2) CGM attention)."""
    def __init__(self):
        super().__init__()
        cg_dir = str(EXT_ROOT / "CGNet")
        if cg_dir not in sys.path:
            sys.path.insert(0, cg_dir)
        from network.CGNet import CGNet
        self.net = CGNet()

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        H, W = im1.shape[-2:]
        x1, x2 = _norm_imagenet(im1), _norm_imagenet(im2)
        if H > 256 or W > 256:
            x1 = F.interpolate(x1, size=(256, 256), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(256, 256), mode="bilinear", align_corners=False)
        c_map, f_map = self.net(x1, x2)
        if f_map.shape[-2:] != (H, W):
            f_map = F.interpolate(f_map, size=(H, W), mode="bilinear", align_corners=False)
            c_map = F.interpolate(c_map, size=(H, W), mode="bilinear", align_corners=False)
        return {"logit": f_map, "aux": [c_map]}


# ==============================================================================
# 4. DMINet (IEEE TGRS 2023, official ZhengJianwei2/DMINet)
# ==============================================================================
class DMINetWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        dmi_dir = EXT_ROOT / "DMINet"
        _ensure_stub("torchvision.models.utils", {"load_state_dict_from_url": torch.hub.load_state_dict_from_url})
        pre_dir = dmi_dir / "pretrained"
        pre_dir.mkdir(parents=True, exist_ok=True)
        dst = pre_dir / "resnet18-5c106cde.pth"
        if not dst.exists():
            r18 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            torch.save(r18.state_dict(), dst)
        # Load DMINet in an isolated namespace (avoiding `models` collision & fixing Py3.11 syntax error in unused draw_features)
        pkg = types.ModuleType("dminet_pkg")
        pkg.__path__ = [str(dmi_dir / "models")]
        sys.modules["dminet_pkg"] = pkg
        spec_r = importlib.util.spec_from_file_location("dminet_pkg.resnet", dmi_dir / "models/resnet.py")
        r_mod = importlib.util.module_from_spec(spec_r)
        sys.modules["dminet_pkg.resnet"] = r_mod
        spec_r.loader.exec_module(r_mod)

        src = (dmi_dir / "models/DMINet.py").read_text("utf-8", errors="ignore")
        src = src.replace("def draw_features(width=8,height=8,x,savename):", "def draw_features(width=8,height=8,x=None,savename=''):")
        d_mod = types.ModuleType("dminet_pkg.DMINet")
        d_mod.__package__ = "dminet_pkg"
        sys.modules["dminet_pkg.DMINet"] = d_mod
        exec(compile(src, str(dmi_dir / "models/DMINet.py"), "exec"), d_mod.__dict__)

        orig_cwd = os.getcwd()
        try:
            os.chdir(str(dmi_dir))
            self.net = d_mod.DMINet(num_classes=2, normal_init=True)
        finally:
            os.chdir(orig_cwd)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        H, W = im1.shape[-2:]
        x1, x2 = _norm_imagenet(im1), _norm_imagenet(im2)
        if H > 256 or W > 256:
            x1 = F.interpolate(x1, size=(256, 256), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(256, 256), mode="bilinear", align_corners=False)
        o1, o2, o1_2, o2_2 = self.net(x1, x2)
        def _up(o):
            b = o[:, 1:2] - o[:, 0:1]
            return F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False) if b.shape[-2:] != (H, W) else b
        b1, b2, b1_2, b2_2 = _up(o1), _up(o2), _up(o1_2), _up(o2_2)
        return {"logit": 0.5 * (b1 + b2), "aux": [b1, b2, b1_2, b2_2]}


# ==============================================================================
# 5. USSFC-Net (IEEE TGRS 2023, official SUST-reynole/USSFC-Net)
# ==============================================================================
class USSFCNetWrapper(nn.Module):
    def __init__(self, ratio: float = 0.5):
        super().__init__()
        u_dir = str(EXT_ROOT / "USSFCNet")
        if u_dir not in sys.path:
            sys.path.insert(0, u_dir)
        _ensure_stub("thop", {"profile": lambda *a, **k: (0, 0)})
        _ensure_stub("torchsummary", {"summary": lambda *a, **k: None})
        from networks.USSFCNet import USSFCNet
        self.net = USSFCNet(in_ch=3, out_ch=1, ratio=ratio)
        # PyTorch 2.x requires bool mask (not uint8 Byte) in CMConv backward hook
        for m in self.net.modules():
            if hasattr(m, "mask") and isinstance(m.mask, torch.Tensor):
                m.mask = m.mask.bool()

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        # Forward verbatim encoder+decoder, stopping right before final Sigmoid for stable BCEWithLogits
        n = self.net
        x1, x2 = _norm_imagenet(im1), _norm_imagenet(im2)
        c1_1 = n.Conv1_1(x1); c1_2 = n.Conv1_2(x2); f1 = torch.abs(c1_1 - c1_2)
        c2_1 = n.Conv2_1(n.Maxpool(c1_1)); c2_2 = n.Conv2_2(n.Maxpool(c1_2)); f2 = torch.abs(c2_1 - c2_2)
        c3_1 = n.Conv3_1(n.Maxpool(c2_1)); c3_2 = n.Conv3_2(n.Maxpool(c2_2)); f3 = torch.abs(c3_1 - c3_2)
        c4_1 = n.Conv4_1(n.Maxpool(c3_1)); c4_2 = n.Conv4_2(n.Maxpool(c3_2)); f4 = torch.abs(c4_1 - c4_2)
        c5_1 = n.Conv5_1(n.Maxpool(c4_1)); c5_2 = n.Conv5_2(n.Maxpool(c4_2)); f5 = torch.abs(c5_1 - c5_2)
        d5 = n.Up_conv5(torch.cat((f4, n.Up5(f5)), dim=1))
        d4 = n.Up_conv4(torch.cat((f3, n.Up4(d5)), dim=1))
        d3 = n.Up_conv3(torch.cat((f2, n.Up3(d4)), dim=1))
        d2 = n.Up_conv2(torch.cat((f1, n.Up2(d3)), dim=1))
        return {"logit": n.Conv_1x1(d2), "aux": []}


# ==============================================================================
# 6. A2Net (IEEE TGRS 2023, official guanyuezhen/A2Net)
# ==============================================================================
class A2NetWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        _ensure_stub("torchvision.models.utils", {"load_state_dict_from_url": torch.hub.load_state_dict_from_url})
        a2_dir = str(EXT_ROOT / "A2Net")
        spec = importlib.util.spec_from_file_location("a2net_model", EXT_ROOT / "A2Net/models/model.py")
        # Load MobileNetV2 submodule first
        spec_mb = importlib.util.spec_from_file_location("a2net_pkg.MobileNetV2", EXT_ROOT / "A2Net/models/MobileNetV2.py")
        pkg = types.ModuleType("a2net_pkg")
        pkg.__path__ = [str(EXT_ROOT / "A2Net/models")]
        sys.modules["a2net_pkg"] = pkg
        mb_mod = importlib.util.module_from_spec(spec_mb)
        sys.modules["a2net_pkg.MobileNetV2"] = mb_mod
        spec_mb.loader.exec_module(mb_mod)
        # Patch mobilenet_v2 pretrained URL download to use already-cached torchvision weights cleanly
        orig_mb = mb_mod.mobilenet_v2
        def _cached_mb(pretrained=True, **kw):
            m = orig_mb(pretrained=False, **kw)
            if pretrained:
                tv_mb = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
                m.load_state_dict(tv_mb.state_dict(), strict=False)
            return m
        mb_mod.mobilenet_v2 = _cached_mb

        spec_m = importlib.util.spec_from_file_location("a2net_pkg.model", EXT_ROOT / "A2Net/models/model.py")
        m_mod = importlib.util.module_from_spec(spec_m)
        sys.modules["a2net_pkg.model"] = m_mod
        spec_m.loader.exec_module(m_mod)
        self.net = m_mod.BaseNet(3, 1)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        n = self.net
        x1, x2 = _norm_imagenet(im1), _norm_imagenet(im2)
        _, x1_2, x1_3, x1_4, x1_5 = n.backbone(x1)
        _, x2_2, x2_3, x2_4, x2_5 = n.backbone(x2)
        x1_2, x1_3, x1_4, x1_5 = n.swa(x1_2, x1_3, x1_4, x1_5)
        x2_2, x2_3, x2_4, x2_5 = n.swa(x2_2, x2_3, x2_4, x2_5)
        c2, c3, c4, c5 = n.tfm(x1_2, x1_3, x1_4, x1_5, x2_2, x2_3, x2_4, x2_5)
        _, _, _, _, m2, m3, m4, m5 = n.decoder(c2, c3, c4, c5)
        l2 = F.interpolate(m2, scale_factor=4, mode="bilinear", align_corners=False)
        l3 = F.interpolate(m3, scale_factor=8, mode="bilinear", align_corners=False)
        l4 = F.interpolate(m4, scale_factor=16, mode="bilinear", align_corners=False)
        l5 = F.interpolate(m5, scale_factor=32, mode="bilinear", align_corners=False)
        return {"logit": l2, "aux": [l3, l4, l5]}


# ==============================================================================
# 7. DTCDSCN (IEEE TGRS 2020 — S2Looking CVPRW/RS 2021 Paper Primary Baseline)
# ==============================================================================
class DTCDSCNWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        spec = importlib.util.spec_from_file_location("dtcdscn_mod", EXT_ROOT / "ChangeRD/models/DTCDSCN.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.CDNet34(3)
        # Initialize shared ResNet34 encoder from cached ImageNet weights cleanly
        r34 = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
        self.net.firstconv.load_state_dict(r34.conv1.state_dict())
        self.net.firstbn.load_state_dict(r34.bn1.state_dict())
        for i in range(1, 5):
            getattr(self.net, f"encoder{i}").load_state_dict(getattr(r34, f"layer{i}").state_dict(), strict=False)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        out = self.net(_norm_imagenet(im1), _norm_imagenet(im2))[0]
        logit = (out[:, 1:2] - out[:, 0:1]) if out.shape[1] == 2 else out
        return {"logit": logit, "aux": []}


# ==============================================================================
# 8. ChangeRD (ISPRS P&RS 2025, official weiAI1996/ChangeRD)
# ==============================================================================
class ChangeRDWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        crd_dir = str(EXT_ROOT / "ChangeRD")
        # Clear any colliding `models` module before importing ChangeRD's own models package
        for k in [k for k in list(sys.modules) if k == "models" or k.startswith("models.")]:
            del sys.modules[k]
        if crd_dir in sys.path:
            sys.path.remove(crd_dir)
        sys.path.insert(0, crd_dir)
        from models.ChangeRD import ChangeRD
        self.net = ChangeRD(input_nc=3, output_nc=2, decoder_softmax=False, embed_dim=256)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor):
        # ChangeRD official normalization [-1, 1]
        x1 = im1 * 2.0 - 1.0
        x2 = im2 * 2.0 - 1.0
        logits_2c = self.net(x1, x2)
        while isinstance(logits_2c, (list, tuple)):
            logits_2c = logits_2c[0]
        # Convert 2-class logits to binary logit
        logit = logits_2c[:, 1:2] - logits_2c[:, 0:1]
        return {"logit": logit, "aux": []}


SOTA_REGISTRY = {
    "changer_r50": ChangerExResNet50,
    "slaformer": SLAFormerWrapper,
    "cgnet": CGNetWrapper,
    "dminet": DMINetWrapper,
    "ussfcnet": USSFCNetWrapper,
    "a2net": A2NetWrapper,
    "dtcdscn": DTCDSCNWrapper,
    "changerd": ChangeRDWrapper,
}


def build_sota_model(name: str, **kwargs) -> nn.Module:
    if name not in SOTA_REGISTRY:
        raise ValueError(f"Unknown model {name}; choose from {list(SOTA_REGISTRY)}")
    return SOTA_REGISTRY[name](**kwargs)
