# V33 verification and CPU refitting

Use a trusted external review package. Set PKG to its absolute directory containing SHA256SUMS.txt and 03_Data. Keep input files unchanged. The repository contains code only. The RGB-D archive alone does not supply the review package, fitted weights or feature cache.

## Check the distributed summaries

From the repository root, use Python 3.14 in a separate environment.

```sh
python -m pip install -r requirements/requirements.txt
python -B src/reproduction/verify.py "$PKG"
python -B src/reproduction/check_M14.py "$PKG"
```

The verifier checks the package hashes and recomputes summaries from archived outputs. The 10 g calculation is a sensitivity check.

## Refit from cached features

Use Python 3.11 on Linux in a fresh environment. Choose a new local output folder outside the package. Treat its contents as private.

```sh
python -m pip install -r requirements/refit_cpu.txt
python -B src/reproduction/replay.py "$PKG" "$HOME/goose-replay"
```

Inputs include Analysis/refit_features.npz, Analysis/oof.csv and Weight/capture_predictions.csv under 03_Data. The runner blanks all prediction fields and extracts only bird IDs and fold assignments from the fold table for src/reproduction/refit_cpu.py. It compares the regenerated CSV at stored precision, then checks six outputs from src/reproduction/refit_ridge.py by field. A different BLAS or platform can affect exact comparisons. This verifies the fixed design and does not repeat model selection.

## Additional scripts

* src/reproduction/refresh33.py rebuilds derived weight tables from Weight/Measured_kg_211.csv in a scratch copy containing only 03_Data. Run with the scratch root as the first argument. Never run update or export utilities on the archive. No individual corrections are embedded.
* The mask workflow includes training, candidate screening, inference, export and supplementary installation. Set MASK_ROOT for src/segmentation/cutouts.py, MASK_EXPERIMENT for src/reproduction/matched_prepare.py, MASK_WEIGHT_SHA256 and SUPPLEMENT_CAPTURE for grouped export. src/segmentation/install_supplement.py requires GROUPED_ROOT, SUPPLEMENT_WORK, SUPPLEMENT_CAPTURE and SUPPLEMENT_ID. It writes masks and manifests in a working copy.
* For calibration perturbations set C to the external calibration project. Set SPLIT_CAPTURE for surface consistency. The matched baseline scripts require external baseline repositories and their own environments.
* src/reconstruction/batch_complete_t7_all536.py uses src/reconstruction/batch_complete_dev415.py, src/reconstruction/compare_methods.py and src/reconstruction/reconstruct_goose_sdf.py for Neural SDF V2. The batch scope precedes paired-weight filtering. Supply local calibration and input assets and use an isolated writable workspace. PREVIEW_IDS selects optional resampling previews.
* src/phenotyping/ablate.py takes a trusted legacy NPZ, a folder with dev.csv and a new output CSV. Use src/reproduction/refit_ridge.py for the V33 checks.

The two pinned environments cover the checks above. Other scripts are stage-specific and require the additional dependencies in README.md, experiment folders and GPU resources. CPU replay does not validate reconstruction or segmentation from raw frames.
