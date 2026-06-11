---
name: retrain-tree-unet
description: Retrain the tree-crown segmentation UNet from the project's GPKG annotations. Use when the user wants to (re)train the tree-detection model, after changing annotations/bands/hyperparameters, or to refresh best.pt. Covers dataset build -> train -> evaluate.
---

# Retrain the tree-crown UNet

Trains a UNet (ResNet-34 encoder, RGB+NIR) to segment tree canopy in the 0.3 m
tiles, using the GPKG polygon annotations. Full context: `unet/README.md`.

## Preconditions
- Run from the repo root (the dir containing `unet/` and `tiles/`).
- Annotations at `anns-clean/RESULT-90.zip` (90 GPKGs, IDs 136–225; file id = tile id).
- Images at `tiles/<id>/tile_r*_c*.tif` (6-band uint8; bands 1–4 = R,G,B,NIR).
- Deps: `torch`+CUDA, `segmentation-models-pytorch`, `albumentations`, `rasterio`,
  `geopandas`, `shapely`. GPU recommended (~7 min on a Tesla T4).
  Install if missing: `pip install segmentation-models-pytorch albumentations`.

## Steps

1. **Ensure annotations are extracted** (build_dataset.py reads
   `anns-clean/extracted/RESULT 136 +/*.gpkg`):
   ```bash
   ls "anns-clean/extracted/RESULT 136 +"/*.gpkg >/dev/null 2>&1 || \
     unzip -o anns-clean/RESULT-90.zip -d anns-clean/extracted
   ```

2. **Build the patch dataset** (rasterize polygons -> masks, cut into 256² patches):
   ```bash
   rm -rf unet/data && python3 unet/build_dataset.py
   ```
   Expect: `tiles processed: 90`, `patches: 1424`, positive frac ~0.088.

3. **Train** (tile-level 80/20 split, Dice+BCE, 40 epochs, saves best by val IoU):
   ```bash
   python3 unet/train.py 2>&1 | tee unet/train.log
   ```
   Watch the per-epoch `val IoU`. Output: `unet/out/best.pt`, `norm.json`,
   `best_metrics.json`, `history.json`. Baseline best val IoU ≈ 0.52.

   For long runs, launch in the background and wait on the final `BEST val IoU`
   line rather than blocking.

4. **Evaluate** (tunes threshold, writes metrics + overlay viz):
   ```bash
   python3 unet/evaluate.py   # -> out/eval_metrics.json
   python3 unet/viz.py        # -> out/predictions.png
   ```

5. **Report**: val IoU, Dice/F1, precision, recall from `out/eval_metrics.json`.

## Knobs (edit `unet/train.py`)
- `IN_CH` + `BANDS` in build_dataset: `[1,2,3,4]`=RGB+NIR, `[1,2,3]`=RGB only.
- `EPOCHS`, `BATCH`, `LR`, `encoder_name` (`resnet34`/`resnet50`), `encoder_weights`
  (`"imagenet"` or `None` for fully self-contained / no external weights).
- Split ratio: `n_val` (currently 20% of tiles). `SEED` controls the split.

## Notes / gotchas
- Split is **by tile** to avoid patch leakage — keep it that way.
- Val metrics are **optimistic** (used for checkpoint + threshold selection). For a
  clean number add a 3rd held-out test split.
- Do **not** use `ndvi_*.shp` as labels/priors — unreliable.
- `norm.json` (per-channel mean/std from train data) is required by evaluate.py and
  infer_all.py — don't delete it after training.
