# Goose3D-RGBD

West Anhui University

**Calibrated multiview RGB-D reconstruction with neural surface completion for live-weight estimation of unrestrained geese**

[Demo](# Goose - demo) · [Results](#results) · [Methods](#methods) · [Reproduce the analysis](#reproduce-the-analysis) · [Run individual stages](#run-individual-stages) · [Data and citation](#data-and-citation)

![One walking goose shown as a fused color point cloud, a completed surface and a section through nested volume cores.](assets/goose3d.png)

Four cameras see different parts of a goose as it walks through a wire enclosure. Even after the views are aligned, the underside and parts of the neck can remain hidden. **How much of the variation in measured volume comes from the bird, and how much comes from what the cameras happen to see?**

Goose3D combines calibrated depth observations, fits a closed surface to each pass and measures how the enclosed volume changes as the surface moves inward. A regression model combines these geometric descriptors with frozen image features. When a bird makes several passes, the median prediction gives one weight estimate for that bird.

## Demo

[![Four views accumulate in a fixed frame. A separate panel shows the outer contour after neural surface completion.](assets/workflow.gif)](assets/workflow.mp4)

**[Download the 23-second video · MP4 · 720p](assets/workflow.mp4)**

The illustrations and animation show **one real capture of goose 186**. The first eight seconds add cameras 38 (teal), D7 (orange), 49 (blue) and RF (violet) one at a time. All four views were recorded simultaneously. Their points are back-projected with the afternoon FACE calibration and shown in one fixed, body-aligned frame. Only the visibility of each cloud changes during the overlay.

After all four views appear, the right panel shows the **outer contour of the completed Neural SDF V2 mesh** from the same capture. It traces the exterior loop where the mesh intersects the torso plane at X = 0. The two axes use the same millimetre scale. This closed contour illustrates surface completion. To inspect alignment, follow the colored observations in the left panel before they return to RGB.

- **Color points** show the fused observations. In the overview and the rotating sequence after the overlay, the rendering hides points more than 15 mm from the mesh vertices.
- **Orange on the blue mesh** highlights regions where the interpolated distance from mesh vertices to the nearest raw masked point exceeds 10 mm. The batch solver uses its own 5 mm criterion on downsampled surface points to compute the fill fraction.
- **The cutaway** shows a central section through a voxelized mesh. Successive bands represent inward distances of 5, 10, 20, 35 and 50 mm. Gold marks the deepest core shown.

## Results

The study includes **211 individually weighed geese**, **520 synchronized four-view captures** and **2,080 camera views**. Each bird has one scale-reference weight. Each capture supplies a separate observation of its shape and appearance.

![Within-bird volume variation falls from 30.21% for observed-point hulls to 2.03% for completed meshes. Repeated-pass median aggregation reduces MAPE from 11.10% to 10.41% on the same 33 birds.](assets/metrics.png)

**Surface completion.** All 520 captures yielded watertight meshes. Among the 173 birds observed more than once, switching from a convex hull of observed points to a convex hull of mesh samples reduced the median within-bird coefficient of variation in volume from 30.21% to 6.64%. Measuring the enclosed mesh volume reduced it further to 2.03%. These comparisons quantify repeatability. Independent physical volume measurements were unavailable.

**Repeated passes.** For the same 33 holdout birds with multiple passes, the single-pass comparison draws one pass per bird 100 times. Taking the median across all available passes reduced mean absolute percentage error (MAPE) by 0.69 percentage points, with a paired 95% interval of −1.38 to −0.06 points.

### Which birds contribute to each estimate?

| Evaluation | Birds | Bird-level MAPE | Interpretation |
| --- | ---: | ---: | --- |
| Five-fold development evaluation | 128 | 9.47% | Continuous-period subset of the development cohort |
| Conditional weight-label holdout | 42 | **11.04%** | All held-out weight labels, 95% CI 8.36–13.87% |
| After the label-free quality gate | 32 of 42 | 9.76% | Error among retained birds, with 10 requiring another pass or manual weighing |

The full regression split contains **169 development birds (407 passes)** and **42 weight-label holdout birds (113 passes)**. The segmentation adaptation pool was assembled before the weight split. It included 29 images from 20 holdout birds without their weights. The holdout therefore evaluates weight prediction conditional on that image exposure. Fully bird-disjoint validation of the entire pipeline would require a separate segmentation split.

The quality gate requires at least two passes and a mean fill fraction below 0.35. It uses no scale readings. The 32-bird result describes a selected subset. Use the 42-bird result when comparing performance across all arrivals.

## Methods

[Calibration](src/calibration/) · [Segmentation](src/segmentation/) · [Reconstruction](src/reconstruction/) · [Phenotyping](src/phenotyping/) · [Reproduction](src/reproduction/) · [Environments](requirements/)

| Stage | What happens | Entry points |
| --- | --- | --- |
| 01 · Metric calibration | Jointly estimate camera and target poses while sharing rigid face corrections across placements of the calibration box. | [Calibration](src/calibration/calibration.py) · [Perturbation study](src/calibration/perturb.py) |
| 02 · Mask adaptation | Screen candidate masks, review difficult views and fine-tune RF-DETR-Seg-L. Use masks to retain the target bird in each depth view. | [Prepare](src/segmentation/prepare_goose_mask_finetune.py) · [Review](src/segmentation/prepare_goose_hard_round.py) · [Train](src/segmentation/finetune_goose_rf_detr.py) · [Export](src/segmentation/cutouts.py) |
| 03 · Four-view fusion | Back-project masked depth into a common metric frame and filter the merged observations. | [Cloud utilities](src/reconstruction/fusion.py) · [Surface consistency](src/reconstruction/evaluate_surface_consistency_v2.py) |
| 04 · Neural SDF V2 | Fit a signed distance field to each capture using observed surface points, normals, silhouettes and free-space constraints. Extract a closed mesh. | [Batch driver](src/reconstruction/batch_complete_t7_all536.py) · [Solver](src/reconstruction/batch_complete_dev415.py) · [Network and hull](src/reconstruction/compare_methods.py) |
| 05 · Phenotyping | Align the mesh to gravity, voxelize it at 5 mm and measure core volumes and shells at 11 depths from 5 to 60 mm. Combine the 104 geometric features with frozen RGB descriptors. | [Geometry](src/phenotyping/surface_features.py) · [RGB](src/phenotyping/rgb_features.py) |
| 06 · Weight estimation | Fit transforms inside training folds, weight repeated observations by bird, predict each pass and aggregate within bird. | [Regression](src/phenotyping/weight_regression.py) · [Eight-model refit](src/reproduction/refit_cpu.py) · [Ridge analysis](src/reproduction/refit_ridge.py) |

### Why calibrate before fusion?

A change in posture can move the apparent overlap between cameras. The shared-face calibration establishes a common reference before any bird enters the passage. Across six calibration placements, the median radial reprojection error fell by **57.6%** relative to fixed-box calibration. On 100 synthetic geese, direct calibrated fusion reduced mean forward P95 surface error by **72.7%** relative to guarded ICP. The latter comparison uses synthetic geometry with a known reference surface.

### Why measure inward from the surface?

A thin protrusion and a thick torso can contribute to the same outer volume. At each erosion depth, the algorithm counts occupied voxels that remain at least that far from the boundary. Thin structures disappear early while the torso persists. Tracking retained volume and successive shells captures information that a single volume measurement discards.

## Reproduce the analysis

Start with [REPRODUCE.md](REPRODUCE.md) for the full list of external inputs and stage-specific settings. The two CPU workflows below use **separate Python environments**. Both require the frozen V33 review package. The repository provides code, documentation and rendered illustrations. The original observations, labels, checkpoints and feature caches are external.

```bash
git clone https://github.com/LIPB-LAB/Goose3D-RGBD.git
cd Goose3D-RGBD
export PKG="/absolute/path/to/COMPAG_V33_Revision"
test -f "$PKG/SHA256SUMS.txt" && test -d "$PKG/03_Data"
```

### A. Verify archived predictions and statistical summaries

Use this route to check the integrity of the review package, cohort definitions, summary tables and paired comparisons. It requires no GPU.

```bash
python3.14 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements/requirements.txt
.venv-check/bin/python -B src/reproduction/verify.py "$PKG"
.venv-check/bin/python -B src/reproduction/check_M14.py "$PKG"
```

The second command after installation reports a separate 10 g rounding sensitivity analysis. It leaves the stored reference weights intact.

### B. Refit the weight models from cached features

Use this route to check whether the regression code can regenerate the predictions. Choose a **new output directory** outside the frozen package.

```bash
python3.11 -m venv .venv-refit
.venv-refit/bin/python -m pip install -r requirements/refit_cpu.txt
.venv-refit/bin/python -B src/reproduction/replay.py "$PKG" "$HOME/goose-replay-v33"
```

[The runner](src/reproduction/replay.py) clears all eight prediction columns in a working copy, extracts bird IDs and fold assignments, refits the models and compares the regenerated CSV with the reference. It then checks six outputs of the ridge analysis field by field.

| Local verification with the frozen package | Observed outcome |
| --- | --- |
| Package integrity | SHA-256 manifest verified |
| Summary reconstruction | 13 summary files matched within the verifier’s tolerances |
| Eight models × 520 captures | 4,160 predictions regenerated, CSV byte-identical at stored precision |
| Ridge analysis | Six output tables matched numerically |

These checks were run on Linux with [the published code revision](https://github.com/LIPB-LAB/Goose3D-RGBD/tree/cb42ac4a4e94c169dffcd79cb2e7957a3cd8fe99). They start from archived outputs or cached features. Training segmentation from scratch, rerunning all GPU reconstructions and repeating model selection fall outside this CPU replay.

<details>
<summary><strong>Input checklist and common failures</strong></summary>

The paths below are relative to the extracted review package. This is a partial inventory. Keep the full directory intact for hash verification.

```text
COMPAG_V33_Revision/
├── SHA256SUMS.txt
└── 03_Data/
    ├── Analysis/
    │   ├── refit_features.npz
    │   ├── dev_features.npz
    │   ├── dev.csv
    │   ├── oof.csv
    │   └── ridge_folds.csv
    ├── Weight/
    │   ├── Measured_kg_211.csv
    │   ├── capture_predictions.csv
    │   └── bird_predictions.csv
    ├── Geometry/
    ├── Audit29/
    └── Results/
```

- **Missing SHA256SUMS.txt** — set `PKG` to the directory containing the manifest, one level above `03_Data`.
- **Hash mismatch** — check the extraction and package version before running any analysis. Spreadsheet applications can rewrite CSV formatting.
- **Output directory already exists** — supply a fresh path. The runner refuses to overwrite an earlier run.
- **Prediction mismatch** — check the Python version, pinned packages, numerical libraries and fold assignments. The capture table test compares bytes, including column order and line endings.
- **Assertions disabled** — run Python without `-O`. The verification scripts use assertions.
- **Updating derived tables** — use [src/reproduction/refresh33.py](src/reproduction/refresh33.py) only on a separate working copy containing `03_Data`. Preserve the read-only original.

</details>

## Run individual stages

The following examples use your own prepared inputs. Geometry modules use NumPy, SciPy, OpenCV, Pillow, Open3D, trimesh and scikit-image. The learning stages additionally use PyTorch, torchvision, Transformers and RF-DETR. Use a compatible CUDA installation for segmentation training and Neural SDF V2. The two CPU dependency files above cover only their respective verification tasks.

<details>
<summary><strong>Train the segmentation model</strong></summary>

Prepare a reviewed experiment directory with `accepted_labels.json`, `label_decisions.json` and COCO annotations in `dataset/{train,valid,test}/_annotations.coco.json`. Supply a trusted RF-DETR-Seg-L pretrained checkpoint matching the checksum in the training script.

```bash
python src/segmentation/finetune_goose_rf_detr.py \
  --experiment /path/to/reviewed-experiment \
  --weights /path/to/pretrained-checkpoint.pth \
  --epochs 30
```

The training script checks that capture IDs are disjoint across the three image partitions. For a new bird-disjoint study, assign birds to partitions before preparing candidate masks or mining hard examples.

</details>

<details>
<summary><strong>Reconstruct a capture or run the Neural SDF V2 batch solver</strong></summary>

Each capture directory contains `metadata.json` with a `cameras` array. Each camera entry needs a device name, intrinsics and a camera-to-world transform `T_wc`. Provide a depth PNG in millimetres and a foreground mask for every device. The batch loader thresholds grayscale masks above 127.

```text
INPUT_ROOT/
├── manifest.json
└── CAPTURE_ID/
    ├── metadata.json
    ├── 38_depth.png
    ├── 38_mask.png
    └── ... corresponding files for 49, D7 and RF
```

The batch driver reads `manifest.json` with a `rows` array containing `capture`, `goose_id` and `period` for each capture. Run it in a fresh output directory.

```bash
python src/reconstruction/batch_complete_t7_all536.py --inputs INPUT_ROOT --output OUTPUT_ROOT
```

The driver writes a mesh, two point clouds and a completion report under `OUTPUT_ROOT/CAPTURE_ID/fusion/`. The filename refers to the acquisition archive before removal of 16 captures without paired weights. The weight analysis uses 520 captures. Record the effective solver settings for any new run.

The separate [single-capture solver](src/reconstruction/reconstruct_goose_sdf.py) is available for inspecting an individual input.

```bash
python src/reconstruction/reconstruct_goose_sdf.py --inputs INPUT_ROOT --geese CAPTURE_ID --output SINGLE_OUT --no-render
```

</details>

<details>
<summary><strong>Extract features and aggregate predictions</strong></summary>

- Call `extract_biophysics_from_mesh(mesh_path, report_path, up)` with the calibrated gravity-up vector for the acquisition setup.
- Set `RESNET50_CKPT` and `DINOV2_DIR` to trusted local model paths. [src/phenotyping/rgb_features.py](src/phenotyping/rgb_features.py) reads side-view crops named `{capture}_38.jpg` and `{capture}_49.jpg`.
- Call `aggregate_passes(predictions_kg, fill_fractions)` with one bird’s paired arrays. It returns the median prediction in kilograms and the quality-gate decision.

</details>

## Data and citation

The four-view RGB-D recordings are archived in [Mendeley Data](https://doi.org/10.17632/psy9273j8g.1). Public release is scheduled for **20 June 2027** under CC BY 4.0. The data deposit and the separate V33 review package serve different purposes. The recording archive alone does not supply the cached inputs used by the CPU replay.

**Dataset citation**

> Li, Feixiang (2026). *goose-rgbd*. Mendeley Data, V1. [doi:10.17632/psy9273j8g.1](https://doi.org/10.17632/psy9273j8g.1)

For a reproducible methods citation, include the repository URL and the exact commit used. For technical questions, [open an issue](https://github.com/LIPB-LAB/Goose3D-RGBD/issues) with the script name, software versions and a minimal error trace. Keep private records and credentials out of issue reports.
