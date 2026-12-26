# Goose3D-RGBD

Core Python implementations for calibrated multiview RGB-D reconstruction and live-weight estimation of unrestrained geese.

## Processing order

1. **Calibration** — `calibration.py` implements shared rigid corrections for target faces. Supply corner observations, a marker model and an initial camera/target solution to `solve`. Check the returned solver diagnostics.
2. **Segmentation** — `finetune_goose_rf_detr.py` adapts RF-DETR-Seg-L. Supply a reviewed COCO-format experiment folder with train, valid and test splits, accepted_labels.json and label_decisions.json. Use only trusted, independently verified local checkpoints.
3. **Reconstruction** — `fusion.py` provides RGB-D projection and cloud processing. `reconstruct_goose_sdf.py` optimizes an implicit surface for each capture and extracts a watertight mesh.
4. **Features** — `surface_features.py` computes geometry and inward erosion descriptors. Pass the calibrated gravity-up vector for your own setup. `rgb_features.py` extracts frozen visual features from local crops. Set RESNET50_CKPT and DINOV2_DIR to your local model paths.
5. **Regression** — `weight_regression.py` contains grouped sample weighting, training-fold transforms, multimodal prediction and per-bird aggregation. Split by individual before fitting. Supply pass predictions and fill fractions for one bird at a time to `aggregate_passes`.

## Using the modules

Use Python 3.10+ with the dependencies for the modules you use. The geometry routines use NumPy, SciPy, OpenCV, Pillow, Open3D, trimesh and scikit-image. Rendering uses Matplotlib. The learning modules use PyTorch, torchvision, transformers, rfdetr, scikit-learn and CatBoost. Use a CUDA environment for segmentation training and GPU surface fitting.

```sh
python finetune_goose_rf_detr.py --help
python reconstruct_goose_sdf.py --help
python reconstruct_goose_sdf.py --inputs INPUT_ROOT --geese CAPTURE_ID --output OUTPUT_ROOT --no-render
```

Under INPUT_ROOT/CAPTURE_ID supply metadata.json with a cameras list (device, intrinsics, T_wc) and each camera's DEVICE_depth.png and DEVICE_mask.png. See `load_goose_cameras` for units and conventions.

This source-only release contains selected methods adapted for external inputs. Site calibration, raw observations, labels, model weights, cached features, predictions and experiment logs are excluded. The modules require user-supplied inputs and do not constitute a one-command replay of the paper.
