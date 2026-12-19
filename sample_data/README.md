# Bundled Anonymized Sample Pairs (`WallUnalignedCD`)

This directory contains three representative, fully anonymized `512 x 512` RGB satellite image pairs illustrating the unresampled native-$T_2$ data schema of **WallUnalignedCD** (all site names, scene identifiers, and geographic coordinates are stripped for cultural heritage protection):

| Sample Folder | Category | Direction | Native Shift (Med.) | Files Included |
| :--- | :--- | :---: | :---: | :--- |
| `S01_disappearance_shift/` | Wall disappearance (`dir=1`) | `1` | `6.75 m` | `T1.png`, `T2.png`, `valid_T1.png`, `valid_T2.png`, `centerline_T2.png`, `meta.json` |
| `S02_restoration_shift/` | Wall-trace reappearance (`dir=2`; restoration or leaf-off exposure) | `2` | `6.82 m` | `T1.png`, `T2.png`, `valid_T1.png`, `valid_T2.png`, `centerline_T2.png`, `meta.json` |
| `S03_cross_season_negative/` | Cross-season unchanged hard negative (`dir=0`) | `0` | `5.75 m` | `T1.png`, `T2.png`, `valid_T1.png`, `valid_T2.png`, `centerline_T2.png`, `meta.json` |

Run `python tools/verify_sample.py` from the repository root to verify the installation, execute an end-to-end `SGAC-Net` + `TAS-Decode` smoke test, and render quick-look visual comparisons (including red--cyan misalignment anaglyphs) to `outputs/previews/`.

For full access to the **3,798-pair WallUnalignedCD** and **23-corridor KH23** benchmarks, see [docs/DATASET_CARD.md](../docs/DATASET_CARD.md) and [docs/DATA_USE_AGREEMENT.md](../docs/DATA_USE_AGREEMENT.md).
