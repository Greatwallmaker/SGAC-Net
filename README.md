<div align="center">

# SGAC-Net: Structure-Guided Differentiable Alignment and Bidirectional Open-Set Matching for Ming Great Wall Change Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.2-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset Access](https://img.shields.io/badge/Dataset-Controlled%20Academic%20Access-orange.svg)](#wallunalignedcd--kh23-benchmarks)

Official PyTorch implementation, training and evaluation suite, corridor-scale raw GeoTIFF deployment pipeline, and benchmark documentation for **SGAC-Net**, **TAS-Decode**, **WallUnalignedCD**, and **KH23**.

</div>

![SGAC-Net End-to-End Architecture](assets/fig2_architecture.png)

---

## News

- **[2026-12]** Released the complete PyTorch codebase of **SGAC-Net** (three-stage **DS-Align**, bidirectional open-set **DA-Match**, deterministic 1D **TAS-Decode**, flow-supervised & zero-flow self-supervised training, cross-domain WRCD/S2Looking pipelines, streaming GeoTIFF corridor inference, and multi-source GIS risk attribution) alongside 3 anonymized sample tiles for instant zero-download verification.
- **[2026-12]** Released comprehensive benchmark documentation ([DATASET_CARD.md](docs/DATASET_CARD.md)) and the bilingual cultural-heritage Data Use Agreement ([DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)) for **WallUnalignedCD** (`3,798` unresampled sub-meter pairs) and **KH23** (`23` cross-era 50-year 1970s KH-9 to modern 2010–2024 corridors).
- **[Upcoming]** Permanent dataset DOI (Science Data Bank) and pretrained checkpoints for WallUnalignedCD, WRCD-Unaligned, S2Looking, and KH23 will be linked here upon release.

---

## Motivation & Core Paradigm

Detecting directional changes along Ming Great Wall traces only a few meters wide (`2–5 m`) directly from unaligned multitemporal satellite imagery faces three coupled physical challenges: (i) multi-meter orthorectification and mountainous relief offsets (`3.99 m` median, up to `38.10 m` peak) that cause narrow walls to lose spatial overlap and trigger parallel double-edge false alarms; (ii) strong cross-season radiometric reversals (`46.7%` of modern pairs) and 50-year archival film noise where offline dense matchers fall back to identity; and (iii) **directional observability asymmetry**, where newly emerged masonry stands out in forward comparison whereas disappeared walls degraded into bare soil or grass blend seamlessly into neighboring earlier-epoch background terrain.

![SGAC-Net Quantitative & Qualitative Overview](assets/fig1_overview.png)

**SGAC-Net** operates directly on the unresampled native $T_2$ grid through four tightly coupled stages:

1. **Dual-Stream Structure--Orientation Encoder (`DINOv3WallEncoder`)**: Combines a satellite-pretrained **DINOv3 ViT-L/16 (SAT-493M)** semantic stream (frozen during Stage-2 bitemporal training; also validated with ImageNet-1K ResNet-50) and a high-resolution RGB edge stem to extract linear-structure priors $\mathbf{P}_t$ and $180^\circ$-unambiguous double-angle tangent fields $\mathbf{O}_t = (\cos 2\theta, \sin 2\theta)$.
2. **Structure-Guided Differentiable Alignment (`DS-Align`)**: Factorizes the backward displacement field $\mathbf{V}_{B\to A}$ under a learnable scalar flow gate (initialized open at $g_{\mathrm{flow}}^{(0)}=+4.0$ under flow supervision / $+1.0$ under self-supervised WallUnalignedCD, and near identity at $-4.5$ on ground-registered S2Looking) into:
   - *Stage A*: Cycle-consistent two-step Cauchy iteratively reweighted least-squares (**Cauchy-IRLS**) global affine estimation;
   - *Stage B*: 8-DOF perspective homography plus smooth coarse relief residuals;
   - *Stage C*: Dual-cue fine local correlation combining RGB-edge and structure--orientation cues.
3. **Bidirectional Open-Set Matching (`DA-Match`)**: Applies a shared local open-set matching operator with a learnable **Null-Unmatched state** ($z_{\mathrm{null}}$) across swapped forward ($B\to A_w$) and reverse ($A_w\to B$) query--reference roles, augmented by $11\times 11$ center--surround flank luminance/ExG contrast, 4-class scene-state **FiLM** conditioning, and decoupled directional heads ($\hat{Y}_{\mathrm{early}}, \hat{Y}_{\mathrm{late}}, \hat{Y}_{\mathrm{any}}$).
4. **Deterministic Centerline Decoding (`TAS-Decode`)**: Converts dense native-$T_2$ change probabilities into crisp 1-pixel centerlines via scene gating, atomic chunk scoring, and greedy spatial-coverage deduplication ($r_{\mathrm{cover}}=5.0\text{ m}$), or outputs dense $512^2$ pixel masks via a lightweight skip refinement head (`9.33 M` trainable parameters for 1D centerlines; `9.55 M` for 2D pixel masks).

---

## Main Benchmark Results

### 1. Primary Benchmark (`WallUnalignedCD`, 659 Geographically Disjoint Test Pairs)

| Paradigm / Method | Trainable Params (M) | Alignment | $\mathrm{CL\_Corr}@5\mathrm{m}$ | $\mathrm{CL\_Comp}@5\mathrm{m}$ | $\mathrm{CL\_F1}@5\mathrm{m}$ | $\mathrm{CL\_Q}@5\mathrm{m}$ | $\mathrm{CL\_F1}@2\mathrm{m}$ | $N_{\mathrm{cc}}^\star$ (GT: 849) | $\mathrm{UT\text{-}FAR}$ $\downarrow$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SEIFNet | 28.60 | Raw | 65.59 | 59.49 | 62.39 | 40.81 | 42.52 | 636 | 10.18 |
| ChangeRD | 29.47 | APT | 72.88 | 55.41 | 62.95 | 40.27 | 42.53 | 400 | **2.35** |
| SAM-CD (ViT-B) | 7.07 | Raw | 62.16 | 64.24 | 63.18 | 41.78 | 42.27 | 940 | 8.88 |
| ChangeMamba | 26.11 | Raw | 65.24 | 69.24 | 67.18 | 46.63 | 48.03 | 795 | 12.53 |
| Post-class. SGAC-Seg (DS-Align, 5 m) | 82.10 | DS-Align | 70.65 | 66.74 | 68.64 | 47.11 | 50.30 | 563 | 19.06 |
| DINOv3-SiamUNet (raw) | 3.07 | Raw | 71.15 | 74.72 | 72.89 | 54.47 | 53.42 | 498 | 6.53 |
| DINOv3-FDAF | 2.73 | FDAF | 71.99 | 76.47 | 74.16 | 56.48 | 53.27 | 380 | 4.18 |
| RoMa v2 + DINOv3-SiamUNet | 3.07 | RoMa v2 | 72.23 | 78.52 | 75.24 | 58.01 | **57.07** | 463 | 8.09 |
| **SGAC-Net (No-Flow-Sup.)** | **9.33** | DS-Align (self-sup.) | 71.51 | 79.87 | 75.46 | 56.40 | 52.17 | **840** | 6.01 |
| **SGAC-Net (Full)** | **9.33** | **DS-Align** | **76.02** | **81.19** | **78.52** | **60.12** | 56.85 | 783 | 4.96 |

- **High-Shift & Disappearance Gains:** On $>5\text{ m}$ shifts, SGAC-Net reaches **79.48%** $\mathrm{CL\_F1}@5\mathrm{m}$ (`+7.88` pp over DINOv3-FDAF, `+5.36` pp over RoMa v2 + DINOv3-SiamUNet); on disappearances ($\mathrm{dir}=1$), it reaches **77.49%** (`+7.19` pp over DINOv3-FDAF).
- **Registration & Latency:** Single-pass DS-Align achieves **0.0% fallback** across all 440 core registration test pairs (`AL_p90 = 4.21 m`, `93.9% <= 5 m`) at **31.5 ms/pair** standalone FP32 with warping; a single BF16 forward pass of SGAC-Net runs at **77.05 ms/pair** (`12.98 pairs/s`, `1.90 GB` peak VRAM on RTX 4090, excluding flip TTA and TAS-Decode), versus `343.53 ms/pair` for RoMa v2 + DINOv3-SiamUNet.
- **Backbone Generality:** Replacing DINOv3 with ImageNet-1K ResNet-50 lifts raw SiamUNet by **+3.95 pp** (`64.61% -> 68.56%`, $p=0.0008$; 3-run mean `69.33 ± 0.73%`), surpassing all non-DINOv3 external baselines.

### 2. Cross-Domain & Cross-Era Generalization

| Benchmark | Protocol | Key Metrics | Best External / Same-Backbone Control | **SGAC-Net (Ours)** |
| :--- | :--- | :--- | :---: | :---: |
| **WRCD-Unaligned** ($\pm 25\text{ px}$ persp., 980 test) | Target-domain supervised | `F1 / IoU1 / UT-FAR` (%) | `58.76 / 41.60 / 6.66` (SEIFNet)<br>`67.44 / 50.87 / 6.90` (DINOv3-FDAF) | **67.01 / 50.39 / 5.83** (`AL_med`: `13.25 -> 5.23 px`) |
| **Native WRCD** ($\approx 4.05\text{ px}$ residual, 980 test) | Zero-shot transfer | `F1 / IoU1 / UT-FAR` (%) | `51.91 / 35.05 / 4.99` (CGNet, sup.)<br>`68.95 / 52.61 / 4.16` (DINOv3-FDAF) | **68.46 / 52.04 / 3.21** |
| **S2Looking** (Zero displacement GT, 1,000 test) | Target-domain supervised | `P / R / F1 / IoU1` (%) | `68.95 / 63.55 / 66.14 / 49.41` (ChangerEx-R50)<br>`66.67 / 68.99 / 67.81 / 51.30` (DINOv3-SiamUNet) | **67.59 / 68.57 / 68.08 / 51.60** (`0.041 px` auto-gated flow) |
| **KH-Eval14** (50-yr 1970s KH-9 -> 2015–2024, 14 corridors) | Zero-shot (`0` KH train) | `Event Rec. / Relax-Rec / Relax-F2` | `82.6 / 36.5 / 11.4` (DINOv3-SiamUNet) | **78.3 / 47.1 / 14.5** ($\hat{Y}_{\mathrm{any}}$)<br>**67.4 / 43.1 / 16.3** ($\hat{Y}_{\mathrm{early}}$) |
| **KH-Eval14** (50-yr 1970s KH-9 -> 2015–2024, 14 corridors) | Few-shot (`KH-Train9`) | `Event Rec. / Relax-Rec / Best F1 / F2` | `89.1 / 44.1 / 15.3 / 25.0` (DINOv3-SiamUNet) | **93.5 (43/46) / 58.7 / 17.6 / 28.1** (`1.453%` flagged @0.25; `38/46`, `0.761%` @0.50) |

- **Corridor-Scale Operational Deployment:** Streams across **102 additional raw Beijing--Hebei GeoTIFF corridors** (`81.23 km²` in `31.53 min` wall-clock / `2.58 km²/min` cumulative scene throughput on one RTX 4090, zero pre-registration), delineating `103.68 km` of predicted bitemporal wall-union centerlines, flagging `3,507` candidate directional change events, and exporting `11,895` monitoring nodes (nominal `20 m` spacing) for exploratory multi-source GIS analysis.

---

## Repository Structure

```text
SGAC-Net/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                   # Architecture, overview, DS-Align, and DA-Match figures
├── configs/
│   ├── wallunalignedcd.yaml                  # Primary WallUnalignedCD 1D centerline config (9.33 M)
│   ├── wrcd_unaligned.yaml                   # WRCD-Unaligned & zero-shot native WRCD config (9.55 M)
│   ├── s2looking.yaml                        # S2Looking zero-flow off-nadir building config (9.55 M)
│   └── kh23_cross_era.yaml                   # KH23 50-year 1970s KH-9 cross-era transfer config
├── docs/
│   ├── DATASET_CARD.md                       # Full WallUnalignedCD, KH23, WRCD-U & S2Looking specs
│   └── DATA_USE_AGREEMENT.md                 # Chinese-English bilingual academic Data Use Agreement
├── sgac_net/
│   ├── models/
│   │   ├── wall_backbone.py                  # DINOv3 ViT-L/16 SAT-493M structure-orientation encoder
│   │   ├── sgac_net.py                       # 3-stage DS-Align + Bidirectional DA-Match + Directional Heads
│   │   ├── tas_decode.py                     # Deterministic 1D Topology-Aware Submodular Decoding
│   │   └── sota_models.py                    # External baseline wrappers for benchmarking
│   └── utils/
│       └── eval_metrics.py                   # CL_Corr/Comp/F1/Q@2m,5m, N_cc, UT-FAR, pixel F1/IoU1, Relax-F1/F2
├── tools/
│   ├── verify_sample.py                      # Instant zero-download smoke test & sample quick-look renderer
│   ├── benchmark_efficiency.py               # Single-GPU Params, FP32 GFLOPs, BF16 latency & VRAM profiler
│   ├── train_stage1_wall.py                  # Stage-1 single-date structure-orientation encoder adaptation
│   ├── build_train_targets.py                # Precomputes 128x128 directional training target cache
│   ├── train_wall.py                         # WallUnalignedCD training & blind-test evaluation (Full)
│   ├── train_wall_noflow.py                  # WallUnalignedCD self-supervised alignment (No-Flow-Sup.)
│   ├── train_wrcd.py                         # WRCD-Unaligned training & zero-shot native WRCD evaluation
│   ├── train_s2looking.py                    # S2Looking zero-flow off-nadir building training & evaluation
│   ├── train_sgac_seg.py                     # Standalone single-date wall centerline extractor (SGAC-Seg)
│   ├── train_dinov3_control.py               # Same-backbone DINOv3-SiamUNet control baseline
│   ├── build_wrcd_unaligned.py               # Deterministic WRCD-Unaligned (+/-25 px perspective) builder
│   ├── run_ablations.py                      # Component & design-form ablation runner
│   ├── infer_corridor.py                     # Streaming Hann-windowed GeoTIFF inference + WGS84 GeoJSON export
│   ├── gis_risk_attribution.py               # Copernicus DEM + ESA WorldCover + OSM spatial feature fusion
│   └── gis_dual_regime_final.py              # 116.0°E dual-regime regression & within-corridor Wilcoxon tests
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

Verify the installation, execute an end-to-end forward pass through `DS-Align`, `DA-Match`, and `TAS-Decode`, check parameter counts (`9.33 M` / `9.55 M`), and render red--cyan misalignment anaglyph previews for all three bundled anonymized pairs in `sample_data/`:

```bash
python tools/verify_sample.py
```

Preview figures are saved to `outputs/previews/`.

### 3. Pretrained Backbone & Environment Setup

Download the pretrained **DINOv3 ViT-L/16 SAT-493M** weights from Meta / Hugging Face and set your local paths via environment variables (all scripts default cleanly to `./data/` and `./outputs/` if unset):

```bash
export SGAC_DINOV3_DIR=/path/to/dinov3-vitl16-pretrain-sat493m
export SGAC_WALL_DATA=./data/WallUnalignedCD
export SGAC_WRCD_RAW=./data/WRCD/data
export SGAC_WRCD_UNALIGNED=./data/WRCD_Unaligned
export SGAC_S2LOOKING_ROOT=./data/S2Looking
export SGAC_OUT_WALL=./outputs/wall
export SGAC_OUT_WRCD=./outputs/wrcd
export SGAC_OUT_S2LOOKING=./outputs/s2looking
```

### 4. Training & Evaluation

```bash
# (a) Stage-1 structure-orientation encoder adaptation & 128x128 target cache
python tools/train_stage1_wall.py
python tools/build_train_targets.py

# (b) WallUnalignedCD: flow-supervised Full SGAC-Net (9.33 M) & self-supervised No-Flow-Sup.
python tools/train_wall.py
python tools/train_wall_noflow.py

# (c) WRCD-Unaligned (+/-25 px perspective) & zero-shot native WRCD
python tools/build_wrcd_unaligned.py
python tools/train_wrcd.py

# (d) S2Looking (zero displacement ground truth, identity-anchored gating)
python tools/train_s2looking.py

# (e) Standalone single-date wall centerline extractor (SGAC-Seg) & ablations
python tools/train_sgac_seg.py
python tools/run_ablations.py --help
```

### 5. Streaming Corridor Deployment, GIS Attribution & Efficiency Profiling

```bash
# Streaming raw GeoTIFF corridor inference + WGS84 GeoJSON export
export SGAC_TIF_ROOT=./data/corridors_raw_tif
python tools/infer_corridor.py --help

# 116.0°E dual-regime geospatial risk attribution & within-corridor Wilcoxon tests
python tools/gis_dual_regime_final.py

# Single-GPU parameter, FP32 GFLOPs, BF16 latency, and VRAM profiling
python tools/benchmark_efficiency.py --out-res 128
python tools/benchmark_efficiency.py --out-res 512
```

---

## WallUnalignedCD & KH23 Benchmarks

| Benchmark | Target | Spatial Resolution | Scale | Native Misalignment | Directional Labels | Hard Negatives |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **WallUnalignedCD** | 1D Ming Great Wall | `0.23 × 0.30 m` | `3,798` pairs (`512²`, `283` sites) | Med. `3.99 m`, max `38.10 m` + analytical flow | Yes (`dir=1, 2, 3`) | `1,417` cross-season / snow / cloud |
| **KH23 (Keyhole)** | 1D Ming Great Wall | `0.26 m` (KH-9 $\approx 0.8\text{--}1.1\text{ m}$) | `23` corridors (`1.80 Gpx`, 1970s–2024) | Residual film/relief (med. `2.97 m`, `eval p90 <= 55.2 m`) | Yes (disapp., `dir=1`) | Intact 50-year walls |

### Dataset Access & Responsible Heritage Compliance

To protect sensitive cultural heritage locations while supporting reproducible research, the full **WallUnalignedCD** and **KH23** archives are distributed under **controlled non-commercial academic access (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement)**. Researchers should review:

- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement & Request Template (中英双语使用协议及申请模板):** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

A permanent Science Data Bank (ScienceDB) DOI portal will be linked here once archive review completes. In the interim, academic access inquiries using the template in [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md) may be opened via GitHub Issues.

---

## Citation

Paper citation details (BibTeX) will be added upon publication. If you use this codebase or the **WallUnalignedCD** / **KH23** benchmarks in your research, please acknowledge this repository (`https://github.com/Greatwallmaker/SGAC-Net`).

---

## License & Acknowledgements

- **Source Code:** Released under the [MIT License](LICENSE).
- **Datasets & Annotations:** Released for non-commercial academic and cultural heritage conservation research under `CC BY-NC-SA 4.0` and the bilingual [Data Use Agreement](docs/DATA_USE_AGREEMENT.md).
- **Acknowledgements:** Our implementation builds upon [DINOv3](https://github.com/facebookresearch/dinov3) and benchmarks public remote sensing datasets including [WRCD](https://github.com/zhou-c-s/UGRoadUpd), [S2Looking](https://github.com/S2Looking/Dataset), declassified USGS KH-9 Hexagon imagery, Copernicus GLO-30 DEM, ESA WorldCover, and OpenStreetMap.
