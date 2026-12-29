# Dataset Card: WallUnalignedCD, KH23, and External Benchmarks

This document specifies the acquisition provenance, native misalignment statistics, zero-leakage geographic splits, directory schema, and evaluation metrics for **WallUnalignedCD** (including **WallUnalignedCD-Reg**) and **KH23** (**KH-Train9** / **KH-Eval14**), alongside the external public benchmarks (**WRCD-Unaligned / Native WRCD** and **S2Looking**) evaluated in **SGAC-Net**.

- **Official Code Repository:** <https://github.com/Greatwallmaker/SGAC-Net>
- **Dataset Hosting (Hugging Face Gated Access, Manual Approval):** <https://huggingface.co/datasets/TanWeiJie123/WallUnalignedCD-KH23>
- **Permanent Dataset DOI:** <https://doi.org/10.57967/hf/12484>
- **Access Policy:** Controlled non-commercial academic and heritage conservation access (`CC BY-NC-SA 4.0` + bilingual [DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md)).
- **Peer-Review & Approval Schedule / 同行评审与访问说明:** During peer review, editors and reviewers are granted immediate access via the read-only credentials provided to the editorial office or priority manual approval; general non-commercial academic approvals open upon formal publication. （审稿期间向编辑和审稿人开放即时访问，面向公众的常规学术审批于论文正式发表后开放。）

---

## 1. WallUnalignedCD (Primary Unaligned 1-D Ming Great Wall Benchmark)

### 1.1 Study Area & Native Unresampled Acquisition

| Property | Specification |
| :--- | :--- |
| **Geographic Region** | Ming Great Wall corridor across Beijing and northern Hebei Province, China (`>500 km` span; `116.0°E` material divide between western rammed-earth highlands and eastern brick-and-stone ridges) |
| **Temporal Coverage** | Sub-meter RGB historical satellite imagery (`2005–2025`; `46.7%` strongly cross-seasonal with calendar-month separation $\Delta m \ge 3$ months modulo 12) |
| **Spatial Resolution & Tiling** | Unresampled `512 × 512` RGB pairs preserving native anisotropic WGS84 ground sampling distance (median GSD `0.228 × 0.298 m`) without secondary resampling blur |
| **Native Misalignment** | Multi-sensor orthorectification and steep mountain relief offsets: `3.99 m` median, `38.10 m` maximum, `36.3%` exceeding `5 m`, paired with analytical dense backward displacement fields $\mathbf{V}_{B\to A}^\star$ |
| **Directional Centerlines** | `141.73 km` of native-$T_2$ 1-pixel directional change centerlines (`87.72 km` disappearance `dir=1`, `54.01 km` reappearance from masonry restoration or seasonal leaf-off canopy exposure `dir=2`, `26` bidirectional pairs `dir=3`) |
| **Single-Date Wall Masks** | Bitemporal wall masks and `5,630` single-date views (`980` held-out single-date test views) |

### 1.2 Zero-Leakage Geographic Partitioning (`3,798` Pairs across `283` Sites)

All `283` sites are partitioned strictly by geographic connected component with verified zero cross-split overlap across six criteria (`comp`, `site`, `frame`, `scene`, `native_rgb`, and `spatial_window_overlap`; see `WallUnalignedCD/metadata/audit_report.json`). All exact coordinates, scene IDs, and site/province names have been stripped from the distributed manifests:

| Split | Total Pairs | Positives | Negatives | Sites | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `2,397` | `967` | `1,430` | `173` | Multi-tier hard negatives + analytical displacement |
| **Validation** | `742` | `232` | `510` | `52` | Model selection & TAS-Decode threshold locking |
| **Held-Out Test** | `659` | `276` | `383` | `58` | Includes **`WallUnalignedCD-Reg`** (`440` pairs: `276` positives + `164` core negatives) and `219` remaining unchanged pairs (primarily seasonal/snow/cloud hard negatives); `980` single-date test views |
| **Total** | **`3,798`** | **`1,475`** | **`2,323`** | **`283`** | Includes `1,417` seasonal, snow, and cloud hard negative pairs |

### 1.3 Standard Directory Layout (Release v1.0)

```text
WallUnalignedCD_KH23_v1.0/WallUnalignedCD/
├── metadata/
│   ├── splits.csv                     # Master manifest for all 3,798 pairs
│   ├── audit_report.json              # Six-criterion zero-leakage geographic audit report
│   ├── train_5folds.json              # Five-fold spatial cross-validation splits
│   └── sha256_manifest.txt            # SHA-256 checksums for metadata and split lists
├── list/
│   ├── full_train.txt                 # 2,397 training pair IDs
│   ├── full_val.txt                   # 742 validation pair IDs
│   ├── full_test.txt                  # 659 test pair IDs
│   ├── wallunalignedcd_reg.txt        # 440 WallUnalignedCD-Reg upstream registration test IDs
│   ├── core_test.txt                  # Identical 440-pair alias for direct script compatibility
│   ├── core_train.txt                 # 1,399 core training pair IDs
│   └── core_val.txt                   # 408 core validation pair IDs
├── samples_dev.jsonl                  # Train + Val pair metadata (3,139 pairs)
├── A/                                 # 3,798 unresampled 512x512 T1 RGB tiles (*.png)
├── B/                                 # 3,798 unresampled 512x512 native-T2 RGB tiles (*.png)
├── valid_A/                           # 3,798 T1 binary valid FOV masks (*.png)
├── valid_B/                           # 3,798 T2 binary valid FOV masks (*.png)
├── centerline_B/                      # 3,139 train+val native-T2 1-px change centerlines (*.png)
├── label_B_eval/                      # 3,139 train+val evaluation masks (0: bg, 1: change, 255: ignore)
├── train_aux/                         # 3,139 train+val analytical 64x64 displacement & wall masks (*.npz)
└── sealed_test/                       # 659 geographically isolated held-out test ground truth
    ├── sealed_manifest.jsonl          # 659 test pair metadata
    ├── aux/                           # 659 analytical 64x64 displacement & wall masks (*.npz)
    ├── centerlines/                   # 659 native-T2 1-px change centerlines (*.png)
    └── labels/                        # 659 evaluation masks (*.png)
```

---

## 2. KH23 (Cross-Era 50-Year Keyhole Historical Benchmark)

**KH23** pairs declassified 1970s **KH-9 Hexagon** panchromatic reconnaissance film (`0.8–1.1 m` effective ground resolution) with modern `2010–2024` RGB satellite imagery across `23` anonymized corridors (`KH23_S01`–`KH23_S32`; `0.26 m/px` unified pixel grid, `1.85` gigapixels total) without displacement ground truth or geographic coordinates.

| Property | Specification |
| :--- | :--- |
| **Residual Cross-Era Offset** | `2.97 m` cross-corridor median residual after initial georeferencing; across `KH-Eval14`, per-corridor median offsets span `1.94–8.56 m` and 90th-percentile residuals reach `55.20 m` |
| **Expert Annotations** | `98` verified 50-year optical visibility-loss events (`11.21 km` total) spanning four physical drivers (road cuts, natural collapses, village encroachments, farmland leveling), persistent canopy occlusion, and two minor unclassified events (`KH-Eval14` covers all five named drivers) |
| **Spatial Splits** | **`KH-Train9`**: `9` adaptation corridors (`52` events); **`KH-Eval14`**: `14` held-out test corridors (`46` events, `7.27 km`), minimum inter-split distance `1.81 km` |
| **Evaluation Protocol** | `0.5×` scale (`~0.52 m/px`) via Hann-windowed `512 × 512` tiles (stride `256`, 4-way flip TTA) under `Direct` (RGB + replicated KH-9) and `Pan` (grayscale + histogram-matched KH-9) |

```text
WallUnalignedCD_KH23_v1.0/KH23/
├── metadata/
│   ├── kh23_master_manifest.json      # Corridor geometry, residual stats, and KH-Train9 / KH-Eval14 splits
│   ├── kh23_change_instances.csv      # 98 curated 50-year disappearance instances with driver labels
│   ├── kh_train9.txt                  # 9 KH-Train9 adaptation corridor IDs
│   ├── kh_eval14.txt                  # 14 KH-Eval14 held-out evaluation corridor IDs
│   └── sha256_manifest.txt            # SHA-256 checksums for metadata and GT annotations
├── imagery/<corridor_id>/             # Non-georeferenced kh_registered_manual.tif, modern_image.tif, pixel_meta.json, pair_metadata.json
└── ground_truth/<corridor_id>/        # binary_change_0_1_255.png, semantic_change_mask.png, valid_overlap_mask.png, wall masks, change_gt_{lines,polygons}_px.json
```

---

## 3. External Public Benchmarks

### 3.1 WRCD-Unaligned & Native WRCD (Perspective-Warped Roads)
Built deterministically from the `1.14 m/px` Wuhan Road Change Detection (WRCD / UGRoadUpd) dataset (`1,960` `512 × 512` pairs: `756` train, `196` val, `28` excluded spatial-buffer pairs, and `980` test pairs including `841` unchanged negative tiles) via `tools/build_wrcd_unaligned.py`:
- Applies uniform $\mathcal{U}[-25, +25]\text{ px}$ four-corner perspective homographies to $T_1$ tiles atop native cross-year radiometric variation and co-registration offsets (`13.25 px` full-dataset median displacement, `20.61 px` 90th percentile; `13.17 px` valid-domain test median).
- Models trained on `WRCD-Unaligned` are additionally evaluated **zero-shot** without retraining on native WRCD.

### 3.2 S2Looking (Off-Nadir Rural Buildings)
Public side-looking rural building benchmark (`5,000` `1024 × 1024` pairs of `0.5–0.8 m/px` resolution: `3,500` train / `500` val / `1,000` test) without displacement ground truth and with pronounced off-nadir 3-D roof parallax. Under the official file convention, we assign `A = Image1` (later epoch, newly built footprints in `label1`, `67.5%` of changed pixels) and `B = Image2` (earlier epoch, demolished footprints in `label2`, `32.5%`).

---

## 4. Unified Evaluation Metrics (`sgac_net/utils/eval_metrics.py`)

1. **Buffered Centerline Agreement (ISPRS Linear-Feature Protocol):** $\mathrm{CL\_Corr}@\delta$, $\mathrm{CL\_Comp}@\delta$, $\mathrm{CL\_F1}@\delta$, and buffered centerline quality $\mathrm{CL\_Q}@\delta$ at physical Euclidean tolerances $\delta \in \{2\text{ m}, 5\text{ m}\}$.
2. **Pixel-Wise & Boundary-Relaxed Accuracy:** Foreground `P`, `R`, `F1`, and change-class $\mathrm{IoU}_1$ on WRCD and S2Looking; 4-pixel ($\approx 2.1\text{ m}$) boundary-relaxed `Relax-Prec`, `Relax-Rec`, `Relax-F1`, and `Relax-F2` on KH-Eval14.
3. **Topological Connectivity & False-Alarm Control:** 8-connected skeleton components $N_{\mathrm{cc}}$ (GT reference `849` on WallUnalignedCD), unchanged-tile false-alarm rate (`UT-FAR`, %), and negative-tile false-alarm centerline length (`FA_len`, m).
4. **Upstream Registration & Cross-Era Screening:** Median and 90th-percentile residuals ($\mathrm{AL}_{\mathrm{med}}$, $\mathrm{AL}_{\mathrm{p90}}$), $\le 2\text{ m}$ / $\le 5\text{ m}$ coverage, identity-fallback rate (`FB`, %), 10 m event/length recall, 4-pixel $\mathrm{CL\_Comp}$, and flagged corridor area (%).

---

## 5. Access Policy & Cultural Heritage Compliance

To protect sensitive cultural heritage locations while enabling reproducible academic research, all exact geographic coordinates, GeoTIFF CRS/GeoTransform headers, GeoJSON vectors, raw sensor scene/scan IDs, and site/province/village names have been completely stripped from the distributed **WallUnalignedCD** and **KH23** archives (`v1.0`, local pixel coordinates only with metric GSD `dx`, `dy`, `px_m`), which are additionally hosted on **Hugging Face Hub under Gated Access (Manual Approval)** (`CC BY-NC-SA 4.0` + bilingual [DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md)). Three fully anonymized sample pairs (`sample_data/`) are bundled directly in the GitHub repository for immediate zero-download code verification.
