# Dataset Card: WallUnalignedCD, KH23, and External Benchmarks

This document details the acquisition provenance, native misalignment statistics, annotation and archaeological verification protocols, zero-leakage geographic splits, and evaluation metrics for the **WallUnalignedCD** and **KH23 (Cross-Era Keyhole)** Ming Great Wall benchmarks, alongside the external public benchmarks (**WRCD-Unaligned / Native WRCD** and **S2Looking**) and the **102-corridor operational unseen atlas** evaluated in **SGAC-Net**.

---

## 1. WallUnalignedCD (Primary Unaligned 1D Linear Heritage Benchmark)

### 1.1 Study Area & Native Unresampled Acquisition
| Property | Specification |
| :--- | :--- |
| **Geographic Region** | Ming Dynasty Great Wall corridor across Beijing and northern Hebei Province, China (`114.15°–119.76°E`, `39.19°–41.39°N`, `>500 km` span; `116.0°E` material divide between western rammed-earth highlands and eastern brick-and-stone mountain ridges) |
| **Temporal Coverage** | Sub-meter RGB historical satellite imagery (`2005–2025`; `1,473` distinct historical acquisitions; `46.7%` strongly cross-seasonal with calendar-month separation $\Delta m \ge 3$ months modulo 12) |
| **Spatial Resolution & Tiling** | Unresampled `512 × 512` RGB pairs preserving native anisotropic WGS84 ground sampling distance (median GSD `0.228 × 0.298 m`) without offline resampling blur |
| **Authentic Misalignment** | Native multi-sensor orthorectification and mountainous relief offsets: median `3.99 m`, 90th percentile (`p90`) `9.24 m`, maximum `38.10 m`, with `36.3%` exceeding `5 m` (comparable to or wider than the `2–5 m` wall width), accompanied by analytical dense displacement fields $\mathbf{V}_{B\to A}^\star$ |
| **Directional Centerlines** | `141.73 km` of native-$T_2$ 1-pixel directional centerlines (`87.72 km` disappearance `dir=1`, `54.01 km` restoration `dir=2`, `26` bidirectional co-occurrence pairs `dir=3`; `9.2%` of positive pairs have `<20 m` change length, down to `3.4 m` micro-breaches) |
| **Single-Date Wall Masks** | Bitemporal wall centerline/structure masks across `5,630` hash-deduplicated single-date views (`3,527` train / `1,123` val / `980` held-out test views) |

### 1.2 Zero-Leakage Geographic Partitioning (`3,798` Pairs across `283` Sites)
All `283` sites are partitioned strictly by geographic connected component with verified zero spatial overlap across six criteria (connected component, heritage site, tile, source scene ID, image SHA-256 hash, and WGS84 footprint):

| Split | Total Pairs | Positives | Negatives | Sites | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `2,397` | `967` | `1,430` | `173` | Multi-tier hard negatives + analytical flow |
| **Validation** | `742` | `232` | `510` | `52` | Model selection & TAS-Decode threshold locking (`232` analytical-flow pairs) |
| **Held-Out Test** | `659` | `276` | `383` | `58` | `440` analytical-flow registration pairs (`276` pos + `164` core neg); `980` single-date test views |
| **Total** | **`3,798`** | **`1,475`** | **`2,323`** | **`283`** | Includes `1,417` cross-season / winter-snow / cloud hard negative pairs |

### 1.3 Standard Directory Layout
```text
data/WallUnalignedCD/
├── list/                      # train.txt (2,397), val.txt (742), test.txt (659)
├── samples_dev.jsonl          # Pair metadata (anisotropic dx/dy, direction, seasonality, split)
├── geo_splits.json            # Connected-component zero-leakage geographic split manifest
├── A/                         # 512 x 512 unresampled T1 RGB tiles (*.png)
├── B/                         # 512 x 512 unresampled native-T2 RGB tiles (*.png)
├── valid_A/                   # Binary common/valid FOV masks for T1 (*.png)
├── valid_B/                   # Binary common/valid FOV masks for T2 (*.png)
├── centerline_B/              # Native-T2 1-px directional change centerlines (*.png)
├── label_B_eval/              # Evaluation masks on native-T2 grid (0: bg, 1: change, 255: ignore)
├── train_aux/                 # Analytical 64x64 flow fields & bitemporal wall masks
└── sealed_test/               # Geographically isolated 659-pair blind test set
```

---

## 2. KH23 (Cross-Era 50-Year Keyhole Historical Benchmark)

**KH23** pairs declassified 1970s **KH-9 Hexagon** panchromatic reconnaissance film ($\approx 0.8\text{--}1.1\text{ m}$ effective resolution) with modern RGB satellite imagery (`2010–2024`; `2015–2024` across held-out `KH-Eval14`) across `23` Beijing--Hebei Great Wall corridors (`0.26 m/px` unified analysis grid, `1.80` gigapixels total) without dense displacement ground truth.

| Property | Specification |
| :--- | :--- |
| **Residual Cross-Era Offset** | `2.97 m` median residual centerline offset across corridors after initial georeferencing (`1.47–12.24 m` per-corridor median across all `22` measurable corridors; `1.94–8.56 m` median and up to `55.20 m` `p90` across held-out `KH-Eval14`) |
| **Expert Annotations** | `98` verified 50-year disappearance events (`11.21 km` total) categorized across five drivers: road cuts, natural collapses, persistent woody overgrowth, village encroachments, and farmland leveling |
| **Spatial Splits** | **`KH-Train9`**: `9` spatially disjoint adaptation corridors (`52` events); **`KH-Eval14`**: `14` held-out test corridors (`46` events, `7.27 km`) |
| **Input Protocols** | `Direct` (grayscale-to-RGB) and `Pan` (CDF-matched panchromatic) evaluated at `0.5×` scale ($\approx 0.52\text{ m/px}$) via Hann-windowed `512 × 512` tiles (stride `256`, 4-way flip TTA) |

---

## 3. External Public Benchmarks

### 3.1 WRCD-Unaligned & Native WRCD (1D Perspective-Warped Roads)
Derived deterministically from the public `1.14 m/px` Wuhan Road Change Detection (WRCD) benchmark (`1,960` pairs total: `756` train, `196` val, `28` excluded spatial-buffer pairs, and `980` official test pairs including `841` unchanged negative tiles) using `tools/build_wrcd_unaligned.py`:
- Applies uniform $\mathcal{U}[-25, +25]\text{ px}$ four-corner perspective warps to `512 × 512` $T_1$ images (median displacement `13.25 px`, `p90 = 20.61 px`) atop cross-year radiometric drift and $\approx 4.05\text{ px}$ native residual shift.
- Models trained on `WRCD-Unaligned` are additionally evaluated **zero-shot** without retraining on native WRCD.

### 3.2 S2Looking (Zero-Flow Off-Nadir 2D Buildings)
Public side-looking rural building change detection benchmark (`5,000` `1024 × 1024` pairs: `3,500` train / `500` val / `1,000` test) without displacement ground truth, characterized by 3D off-nadir roof parallax. Following the official dataset convention, `Image1` / `label1` denote the later epoch and newly built footprints (`67.5%` of changed pixels), while `Image2` / `label2` denote the earlier epoch and demolished footprints (`32.5%`).

---

## 4. Operational Unseen Atlas & Multi-Source GIS Covariates

To verify full-scene deployment beyond pre-cropped tiles, SGAC-Net is streamed across **102 unseen raw GeoTIFF corridors** (`8` Beijing, `94` Hebei; `114.34°–119.80°E`, `39.14°–41.37°N`; `81.23 km²`, zero overlap with the `283` WallUnalignedCD sites) without external pre-registration, yielding `103.68 km` of aligned bitemporal wall-union baseline, flagging `3,507` candidate directional change events, and exporting `11,895` monitoring nodes (`20 m` spacing). Regional geospatial risk attribution fuses:
- **Copernicus GLO-30 DEM** (`30 m` elevation, slope, aspect northness $\cos(\text{aspect})$, and topographic position index TPI),
- **ESA WorldCover 10 m** (cropland, built-up, forest canopy cover), and
- **OpenStreetMap (OSM)** road and settlement vectors.

---

## 5. Unified Evaluation Metrics (`sgac_net/utils/eval_metrics.py`)

1. **Buffered Centerline Agreement (ISPRS Protocol):** $\mathrm{CL\_Corr}@\delta$, $\mathrm{CL\_Comp}@\delta$, $\mathrm{CL\_F1}@\delta$, and directional buffered-line quality $\mathrm{CL\_Q}@\delta$ at physical tolerances $\delta \in \{2\text{ m}, 5\text{ m}\}$ on anisotropic WGS84 grids.
2. **Pixel-Wise & Boundary-Relaxed Accuracy:** Foreground `P`, `R`, `F1`, and change-class `IoU_1` on WRCD and S2Looking; 4-pixel ($\approx 2.1\text{ m}$) boundary-relaxed `Relax-Prec`, `Relax-Rec`, `Relax-F1`, and `Relax-F2` on 50-year KH-Eval14.
3. **Topological Connectivity & False-Alarm Control:** 8-connected skeleton component count ($N_{\mathrm{cc}}$, GT reference `849` on WallUnalignedCD), unchanged-tile false-alarm rate (`UT-FAR`, %), and total negative-scene false-alarm length (`FA_len`, m).
4. **Upstream Registration & Cross-Era Screening:** Median and 90th-percentile alignment residuals ($\mathrm{AL}_{\mathrm{med}}$, $\mathrm{AL}_{\mathrm{p90}}$ in meters), $\le 2\text{ m}$ / $\le 5\text{ m}$ coverage, identity-fallback rate (`FB`, %), 10 m event/length recall, and flagged corridor screening area (%).

---

## 6. Access Policy & Cultural Heritage Compliance

To support responsible cultural heritage preservation, the full **WallUnalignedCD** and **KH23** benchmark archives are distributed for **non-commercial academic research and cultural heritage conservation under controlled access (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement)**. Before requesting full benchmark access, please review [DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md). Three fully anonymized sample pairs (`sample_data/`) are bundled directly in this repository for immediate code verification.
