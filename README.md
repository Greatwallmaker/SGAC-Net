<div align="center">

# SGAC-Net: Structure-Guided Alignment and Bidirectional Matching for Directional Change Detection of the Ming Great Wall

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.2-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset: Hugging Face Gated](https://img.shields.io/badge/Dataset-HF%20Gated%20Access-yellow.svg)](https://huggingface.co/datasets/TanWeiJie123/WallUnalignedCD-KH23)
[![Dataset DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12484-blue.svg)](https://doi.org/10.57967/hf/12484)

Official PyTorch implementation, training and evaluation scripts, and benchmark documentation for **SGAC-Net**, **TAS-Decode**, **WallUnalignedCD**, and **KH23**.

</div>

![SGAC-Net Architecture](assets/fig2_architecture.png)

---

## News

- **[2026-12]** Released the complete PyTorch codebase of **SGAC-Net** (dual-stream structure-orientation encoder, three-stage **DS-Align**, bidirectional open-set **DA-Match**, 1-D **TAS-Decode**, displacement-supervised & self-supervised training, cross-domain **WRCD** / **S2Looking** and 50-year **KH23** evaluation pipelines, plus 3 anonymized sample pairs for zero-download verification).
- **[2026-12]** Published the standardized **WallUnalignedCD & KH23 (v1.0)** benchmark archives under **Hugging Face Gated Access (Manual Approval)** at [TanWeiJie123/WallUnalignedCD-KH23](https://huggingface.co/datasets/TanWeiJie123/WallUnalignedCD-KH23) with permanent DataCite DOI [`10.57967/hf/12484`](https://doi.org/10.57967/hf/12484), full documentation ([DATASET_CARD.md](docs/DATASET_CARD.md)), and the bilingual Data Use Agreement ([DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)). *Note: During peer review, editors and reviewers have immediate access via the read-only access credentials provided to the journal or priority manual approval; general non-commercial academic approvals open upon formal publication.*
- **[Upcoming]** Pretrained SGAC-Net checkpoints and formal paper BibTeX will be linked here upon manuscript publication.

---

## Method Overview

Monitoring wall-trace disappearance and reappearance along narrow `2–5 m` Ming Great Wall ramparts directly from unaligned multitemporal satellite imagery faces three coupled challenges: (i) multi-meter orthorectification and steep mountain relief offsets (`3.99 m` median, `38.10 m` maximum) that cause narrow walls to lose spatial overlap and trigger parallel double-edge false alarms; (ii) strong seasonal radiometric variations (`46.7%` cross-season pairs) and 50-year archival film distortion where offline dense matchers revert to identity; and (iii) **directional observability bias**, where newly visible masonry stands out in forward comparison whereas collapsed or eroded walls turning into bare soil or grass match adjacent earlier background and go undetected.

![SGAC-Net Quantitative and Qualitative Overview](assets/fig1_overview.png)

**SGAC-Net** operates directly on the unresampled native $T_2$ target grid through four sequential modules:

1. **Siamese Dual-Stream Encoder (`DINOv3WallEncoder`)**: Combines satellite-pretrained **DINOv3 ViT-L/16 (SAT-493M)** semantics (top-6 blocks fine-tuned in Stage 1, top-4 blocks fine-tuned on S2Looking/KH-Train9, lower blocks frozen; also validated with ImageNet-1K ResNet-50) and a high-resolution RGB edge stem to predict explicit linear-structure priors $\mathbf{P}_t$ and $180^\circ$-unambiguous double-angle tangent fields $\mathbf{O}_t = (\cos 2\theta_t, \sin 2\theta_t)$.
2. **Structure-Guided Alignment (`DS-Align`)**: Decomposes the backward displacement field $\tilde{\mathbf{V}}_{B\to A}$ under a learnable identity-anchored scalar displacement gate $\sigma(g_{\mathrm{flow}})$ into three stages:
   - *Stage A*: Cycle-consistent two-step Cauchy iteratively reweighted least squares (**Cauchy-IRLS**) global affine alignment;
   - *Stage B*: 8-DOF perspective homography and smooth low-frequency relief residual;
   - *Stage C*: Dual-cue fine local correlation combining RGB-edge and structure-tangent cues.
3. **Bidirectional Open-Set Matching (`DA-Match`)**: Executes one shared $5\times 5$ open-set local matching operator with a **learnable null logit** ($z_{\mathrm{null}}$) across swapped forward ($B\to A_w$) and reverse ($A_w\to B$) query-reference roles, paired with $11\times 11$ local-mean-subtracted flank radiometric contrast (luminance/ExG) and 4-class scene-state **FiLM** modulation.
4. **Directional Decoding (`TAS-Decode` / 2-D Skip Head)**: Decoupled disappearance ($\hat{Y}_{\mathrm{early}}$) and reappearance ($\hat{Y}_{\mathrm{late}}$) heads fuse into unified change ($\hat{Y}_{\mathrm{any}}$) and endpoint ($\hat{Y}_{\mathrm{ep}}$) posteriors, paired with 1-D **Topology-Aware Skeleton Decoding (`TAS-Decode`)** on linear corridors (`9.33 M` trainable parameters) or a lightweight 2-D skip refinement head on dense-mask benchmarks (`9.55 M` trainable parameters).

---

## Main Benchmark Results

### 1. Ming Great Wall Primary Benchmark (`WallUnalignedCD`)

| Method | Trainable Params (M) | Alignment | $\mathrm{CL\_Corr}@5\mathrm{m}$ | $\mathrm{CL\_Comp}@5\mathrm{m}$ | $\mathrm{CL\_F1}@5\mathrm{m}$ | $\mathrm{CL\_Q}@5\mathrm{m}$ | $\mathrm{CL\_F1}@2\mathrm{m}$ | $N_{\mathrm{cc}}^\star$ (GT: 849) | $\mathrm{UT\text{-}FAR}$ $\downarrow$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SEIFNet | 28.60 | Raw | 65.59 | 59.49 | 62.39 | 40.81 | 42.52 | 636 | 10.18 |
| ChangeRD | 29.47 | APT | 72.88 | 55.41 | 62.95 | 40.27 | 42.53 | 400 | **2.35** |
| SAM-CD (ViT-B) | 7.07 | Raw | 62.16 | 64.24 | 63.18 | 41.78 | 42.27 | 940 | 8.88 |
| ChangeMamba | 26.11 | Raw | 65.24 | 69.24 | 67.18 | 46.63 | 48.03 | **795** | 12.53 |
| SGAC-Seg (Extract-Compare, DS-Align)† | 82.10 | DS-Align | 70.65 | 66.74 | 68.64 | 47.11 | 50.30 | 563 | 19.06 |
| DINOv3-SiamUNet | 3.07 | Raw | 71.15 | 74.72 | 72.89 | 54.47 | 53.42 | 498 | 6.53 |
| DINOv3-FDAF | 2.73 | FDAF | 71.99 | 76.47 | 74.16 | 56.48 | 53.27 | 380 | 4.18 |
| RoMa v2 + DINOv3-SiamUNet | 3.07 | RoMa v2 | 72.23 | 78.52 | 75.24 | 58.01 | **57.07** | 463 | 8.09 |
| **SGAC-Net** | **9.33** | **DS-Align** | **76.02** | **81.19** | **78.52** | **60.12** | 56.85 | 783 | 4.96 |

*Note: Foundation-model rows exclude the frozen encoder/backbone (`305.2 M` dual-stream DINOv3 encoder; `94.38 M` total SAM-CD parameters); `SGAC-Seg`† includes its six fine-tuned DINOv3 ViT blocks, and two-stage registration rows report detector parameters only.*

- **Self-Supervised Alignment (No Displacement GT):** Trained without analytical displacement labels via Eq. (10), SGAC-Net attains **75.46%** $\mathrm{CL\_F1}@5\mathrm{m}$, `N_cc = 840`, and `6.01%` UT-FAR (`+2.57` pp over raw DINOv3-SiamUNet, `p = 0.0030`).
- **Upstream Registration (`WallUnalignedCD-Reg`):** Single-pass DS-Align achieves **0.0% identity fallback**, `4.21 m` $\mathrm{AL}_{\mathrm{p90}}$, and **93.9%** $\le 5\text{ m}$ coverage at **31.5 ms/pair** standalone FP32 latency (`20.3 ms/pair` embedded BF16).
- **Backbone Generality (ResNet-50):** Substituting ImageNet-1K ResNet-50 for DINOv3 yields a 3-seed mean of **69.33 ± 0.73%** $\mathrm{CL\_F1}@5\mathrm{m}$ (`+3.95` pp default-seed gain over raw ResNet-50-SiamUNet, `p = 0.0008`), surpassing all non-DINOv3 external baselines.

### 2. Cross-Domain & Cross-Era Generalization

| Benchmark | Protocol | Key Metrics | Best External / Same-Backbone Control | **SGAC-Net (Ours)** |
| :--- | :--- | :--- | :---: | :---: |
| **WRCD-Unaligned** ($\pm 25\text{ px}$ perspective) | Target-domain supervised | `F1 / IoU1 / CL_F1@5m / UT-FAR` (%) | `58.76 / 41.60 / 51.69 / 6.66` (SEIFNet)<br>`66.17 / 49.45 / 53.24 / 5.59` (DINOv3-SiamUNet) | **67.01 / 50.39 / 54.54 / 5.83** (`AL_med`: `13.17 -> 5.23 px`) |
| **Native WRCD** (native co-registration offsets) | Zero-shot transfer | `F1 / IoU1 / CL_F1@5m / UT-FAR` (%) | `51.91 / 35.05 / 45.71 / 4.99` (CGNet, sup.)<br>`67.06 / 50.45 / 54.14 / 6.78` (DINOv3-SiamUNet, sup.) | **68.46 / 52.04 / 56.36 / 3.21** |
| **S2Looking** (Off-nadir buildings, zero displacement GT) | Target-domain supervised | `P / R / F1 / IoU1` (%) | `68.95 / 63.55 / 66.14 / 49.41` (ChangerEx-R50)<br>`66.67 / 68.99 / 67.81 / 51.30` (DINOv3-SiamUNet, `3.17 M`) | **67.59 / 68.57 / 68.08 / 51.60** (`0.041 px` auto-gated displacement) |
| **KH-Eval14** (50-year 1970s KH-9 -> modern) | Zero-shot | `Event Rec. / Relax-Rec / Relax-F2` (%) | `82.6 / 36.5 / 11.4` (DINOv3-SiamUNet) | **67.4 / 43.1 / 16.3** ($\hat{Y}_{\mathrm{early}}$, `2.602%` flagged) |
| **KH-Eval14** (50-year 1970s KH-9 -> modern) | Few-shot (`KH-Train9`) | `Event Rec. / Relax-Rec / Best F1 / F2` (%) | `89.1 / 44.1 / 15.3 / 25.0` (DINOv3-SiamUNet) | **93.5 / 58.7 / 17.6 / 28.1** (`1.453%` flagged @0.25) |

---

## Repository Structure

```text
SGAC-Net/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                   # High-resolution paper overview and module figures
├── configs/
│   ├── wallunalignedcd.yaml                  # WallUnalignedCD 1-D centerline config (9.33 M)
│   ├── wrcd_unaligned.yaml                   # WRCD-Unaligned & zero-shot native WRCD config (9.55 M)
│   ├── s2looking.yaml                        # S2Looking self-supervised off-nadir building config (9.55 M)
│   └── kh23_cross_era.yaml                   # KH23 50-year 1970s KH-9 cross-era transfer config
├── docs/
│   ├── DATASET_CARD.md                       # WallUnalignedCD, WallUnalignedCD-Reg, KH23, WRCD & S2Looking specs
│   └── DATA_USE_AGREEMENT.md                 # Bilingual Data Use Agreement & Hugging Face Gated Access guide
├── sgac_net/
│   ├── models/
│   │   ├── wall_backbone.py                  # Dual-stream DINOv3 ViT-L/16 + RGB edge structure-tangent encoder
│   │   ├── sgac_net.py                       # 3-stage DS-Align + Bidirectional DA-Match + Directional Heads
│   │   ├── tas_decode.py                     # 1-D Topology-Aware Skeleton Decoding (TAS-Decode)
│   │   └── sota_models.py                    # External baseline wrappers for benchmarking
│   └── utils/
│       └── eval_metrics.py                   # CL_Corr/Comp/F1/Q@2m,5m, N_cc, UT-FAR, pixel F1/IoU1, Relax-F1/F2
├── tools/
│   ├── verify_sample.py                      # Instant zero-download smoke test & sample quick-look renderer
│   ├── benchmark_efficiency.py               # Single-GPU parameter, GFLOP, latency, and VRAM profiler
│   ├── train_stage1_wall.py                  # Stage-1 single-date structure-tangent encoder adaptation
│   ├── build_train_targets.py                # Precomputes 128x128 directional training target cache
│   ├── train_wall.py                         # WallUnalignedCD displacement-supervised training & test evaluation
│   ├── train_wall_noflow.py                  # WallUnalignedCD self-supervised alignment training
│   ├── train_eval_kh23.py                    # KH23 50-year zero-shot & few-shot (KH-Train9 -> KH-Eval14) pipeline
│   ├── build_wrcd_unaligned.py               # Deterministic WRCD-Unaligned (+/-25 px perspective) builder
│   ├── train_wrcd.py                         # WRCD-Unaligned training & zero-shot native WRCD evaluation
│   ├── train_s2looking.py                    # S2Looking self-supervised alignment training & evaluation
│   ├── train_sgac_seg.py                     # Standalone single-date wall extractor (SGAC-Seg)
│   ├── eval_postclass_sgac_seg.py            # Extract-then-compare SGAC-Seg baseline (Raw/RoMa v2/DS-Align/Oracle)
│   ├── align_romav2.py                       # Optional offline 3-tier RoMa v2 displacement exporter (requires romav2)
│   ├── train_dinov3_control.py               # Same-backbone DINOv3-SiamUNet control baseline (raw & RoMa v2)
│   ├── train_dinov3_fdaf_cldice.py           # Same-backbone DINOv3-FDAF & Soft-clDice strong baselines
│   ├── train_dinov3_wrcd_ctrl.py             # Same-backbone DINOv3-SiamUNet control on WRCD-Unaligned & Native WRCD
│   ├── eval_paired_bootstrap.py              # Exact B=10,000 paired bootstrap significance evaluator on sealed_test
│   ├── run_ablations.py                      # Component and operator-form ablation runner
│   └── infer_corridor.py                     # Streaming Hann-windowed GeoTIFF corridor inference + GeoJSON export
└── sample_data/                              # 3 anonymized 512x512 WallUnalignedCD pairs for instant verification
```

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Greatwallmaker/SGAC-Net.git
cd SGAC-Net

conda create -n sgacnet python=3.10 -y
conda activate sgacnet
pip install -r requirements.txt
```

### 2. Zero-Download Quick Verification on Bundled Sample Pairs

Verify package imports, check exact trainable parameter counts (`9.33 M` for 1-D centerlines, `9.55 M` for 2-D dense masks), execute an end-to-end forward pass through `DS-Align`, `DA-Match`, and `TAS-Decode`, and render red-cyan misalignment anaglyph previews for all three bundled anonymized pairs in `sample_data/`:

```bash
python tools/verify_sample.py
```

Preview figures are saved to `outputs/previews/`.

### 3. Pretrained Backbone & Dataset Paths

Download the satellite-pretrained **DINOv3 ViT-L/16 (SAT-493M)** weights from Meta / Hugging Face and configure dataset paths via environment variables (after extracting the Hugging Face Gated Dataset archives into `./data/WallUnalignedCD_KH23_v1.0/`):

```bash
export SGAC_DINOV3_DIR=/path/to/dinov3-vitl16-pretrain-sat493m
export SGAC_WALL_DATA=./data/WallUnalignedCD_KH23_v1.0/WallUnalignedCD
export SGAC_KH23_ROOT=./data/WallUnalignedCD_KH23_v1.0/KH23
export SGAC_WRCD_RAW=./data/WRCD/data
export SGAC_WRCD_UNALIGNED=./data/WRCD_Unaligned
export SGAC_S2LOOKING_ROOT=./data/S2Looking
export SGAC_OUT_WALL=./outputs/wall
export SGAC_OUT_KH23=./outputs/kh23
export SGAC_OUT_WRCD=./outputs/wrcd
export SGAC_OUT_S2LOOKING=./outputs/s2looking
```

### 4. Training & Evaluation

```bash
# (a) Stage-1 structure-tangent encoder adaptation & 128x128 directional target cache
python tools/train_stage1_wall.py
python tools/build_train_targets.py

# (b) WallUnalignedCD: displacement-supervised SGAC-Net (9.33 M) & self-supervised alignment control
python tools/train_wall.py
python tools/train_wall_noflow.py

# (c) KH23 50-year cross-era zero-shot transfer & few-shot adaptation (KH-Train9 -> KH-Eval14)
python tools/train_eval_kh23.py --stage all

# (d) WRCD-Unaligned (+/-25 px perspective) & zero-shot native WRCD
python tools/build_wrcd_unaligned.py
python tools/train_wrcd.py --stage all --unaligned 1

# (e) S2Looking (off-nadir buildings, zero displacement ground truth)
python tools/train_s2looking.py

# (f) Standalone single-date wall extractor (SGAC-Seg), extract-then-compare, strong controls, ablations & paired bootstrap
python tools/train_sgac_seg.py
python tools/eval_postclass_sgac_seg.py --regimes raw dsalign oracle_gt
python tools/train_dinov3_control.py --mode raw
python tools/train_dinov3_fdaf_cldice.py --models fdaf
python tools/train_dinov3_wrcd_ctrl.py --mode all
python tools/run_ablations.py --help
python tools/eval_paired_bootstrap.py --help
```

> **Optional third-party baseline dependencies:** Running SGAC-Net itself requires only `requirements.txt` and DINOv3 weights. Optional external comparison utilities require separate third-party packages: `tools/align_romav2.py` (and `--mode romav2` / `--models cldice_romav2` controls) requires installing [RoMa v2](https://github.com/Parskatt/RoMa), and `sgac_net/models/sota_models.py` wraps external baseline repositories placed under `$SGAC_EXT_BASELINES` (default `./third_party/baselines`).

### 5. Corridor-Scale GeoTIFF Inference & Efficiency Profiling

```bash
# Streaming Hann-windowed GeoTIFF corridor inference + WGS84 GeoJSON export
python tools/infer_corridor.py \
  --tif_a /path/to/T1.tif \
  --tif_b /path/to/T2.tif \
  --stage1_ckpt ./outputs/stage1_wall/best_wall_backbone.pt \
  --sgac_ckpt ./outputs/wall/sgac_single_best.pt \
  --out_dir ./outputs/corridor_pred

# Single-GPU parameter, FP32 GFLOPs, BF16 latency, and peak VRAM profiling
python tools/benchmark_efficiency.py --out-res 128
python tools/benchmark_efficiency.py --out-res 512
```

---

## WallUnalignedCD & KH23 Benchmarks

| Benchmark | Target | Spatial Resolution | Scale & Splits | Native Misalignment | Directional Labels |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **WallUnalignedCD** (incl. **WallUnalignedCD-Reg**) | 1-D Ming Great Wall | `0.228 × 0.298 m` median | `3,798` pairs (`2,397` train / `742` val / `659` test; `440`-pair `WallUnalignedCD-Reg`; `5,630` single-date views) | `3.99 m` med., `38.10 m` max + analytical displacement | `dir=0, 1, 2, 3` |
| **KH23** (**KH-Train9** / **KH-Eval14**) | 1-D Ming Great Wall | `0.26 m/px` grid (KH-9 `0.8–1.1 m`) | `23` corridors (`1.85` Gpx; `9` `KH-Train9` / `14` `KH-Eval14`; `98` 50-year disappearance events) | `2.97 m` med., `KH-Eval14 p90 <= 55.20 m` | Disappearance (`dir=1`) |

### Hugging Face Gated Access & Cultural Heritage Compliance

> **Peer-Review & Access Policy / 同行评审与访问说明:** During manuscript peer review, editors and reviewers are granted immediate access to the full non-georeferenced **WallUnalignedCD & KH23 (v1.0)** archives via the read-only access credentials provided to the editorial office or priority manual approval. General non-commercial academic access opens via manual approval upon formal publication.  
> 论文同行评审期间，编辑与审稿人可通过向编辑部提供的只读访问凭证或优先审批即时获取完整去地理坐标数据集；面向一般研究者的常规审批将于论文正式发表后开放。

To protect sensitive cultural heritage locations while supporting reproducible research, all exact geographic coordinates, GeoTIFF spatial headers (`CRS`/`GeoTransform`), GeoJSON vectors, raw sensor scene/scan IDs, and site/province/village names are completely stripped from both the bundled `sample_data/` and the full **WallUnalignedCD** and **KH23** benchmark archives (`v1.0`, local pixel coordinates only with metric GSD `dx`, `dy`, `px_m`), which are additionally distributed via **Hugging Face Gated Access (Manual Approval)** (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement):

- **Hugging Face Dataset Portal:** <https://huggingface.co/datasets/TanWeiJie123/WallUnalignedCD-KH23> *(submit the bilingual access request form on Hugging Face for manual review)*
- **Permanent Dataset DOI:** [`https://doi.org/10.57967/hf/12484`](https://doi.org/10.57967/hf/12484)
- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement & Access Guide (中英双语使用协议及申请指南):** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

After approval, download the archives via `hf download TanWeiJie123/WallUnalignedCD-KH23 --repo-type dataset --local-dir ./WallUnalignedCD_KH23_v1.0_archives`, enter the download folder (`cd WallUnalignedCD_KH23_v1.0_archives`), verify `sha256sum -c SHA256SUMS.txt`, extract all five archives into `../data` via `for z in *.zip; do unzip -q "$z" -d ../data; done` (each `.zip` already contains the `WallUnalignedCD_KH23_v1.0/` root directory), and run `python ../data/WallUnalignedCD_KH23_v1.0/verify_dataset.py` to verify all files, splits, and checksums.

---

## Citation

If you use this codebase or the **WallUnalignedCD** / **KH23** benchmarks in your research, please cite the published dataset record and acknowledge this repository (`https://github.com/Greatwallmaker/SGAC-Net`). Paper bibliographic details will be added upon formal publication.

```bibtex
@misc{tan_wei_jie_2026,
	author       = { Tan Wei Jie },
	title        = { WallUnalignedCD-KH23 (v1.0) },
	year         = 2026,
	url          = { https://huggingface.co/datasets/TanWeiJie123/WallUnalignedCD-KH23 },
	doi          = { 10.57967/hf/12484 },
	publisher    = { Hugging Face }
}
```

---

## License & Acknowledgements

- **Source Code:** Released under the [MIT License](LICENSE).
- **Datasets & Annotations:** Released for non-commercial academic and cultural heritage conservation research under `CC BY-NC-SA 4.0` and the bilingual [Data Use Agreement](docs/DATA_USE_AGREEMENT.md) via Hugging Face Gated Access (Manual Approval).
- **Acknowledgements:** Our implementation builds upon [DINOv3](https://github.com/facebookresearch/dinov3) and evaluates public remote sensing datasets including [WRCD / UGRoadUpd](https://github.com/fightingMinty/Road-Change-Detection-Dataset), [S2Looking](https://github.com/S2Looking/Dataset), and declassified USGS KH-9 Hexagon reconnaissance imagery.
