# Tree-Crown Segmentation UNet

A UNet semantic-segmentation baseline that detects tree canopy in 0.3 m satellite
tiles and exports georeferenced tree-crown polygons.

> Trained **from scratch on the project's own annotations**. The only external
> weight is a generic **ImageNet-pretrained ResNet-34 encoder** (auto-downloaded
> from HuggingFace Hub on first run). No third-party tree model, nothing from
> "aidash", nothing uploaded. To go fully self-contained, set
> `encoder_weights=None` in `train.py`.

This is a separate approach from the DeepForest+SAM pipeline in `../pipeline/`
(which uses `../weights/sam2.1_hiera_large.pt`). The UNet does **not** use any of
those files.

---

## Data

| Item | Detail |
|------|--------|
| Images | `../tiles/<id>/tile_r*_c*.tif` — 644 tiles, 1000×1000 px, **6-band uint8**, 0.3 m/px, EPSG:32643 |
| Bands used | **1=R, 2=G, 3=B, 4=NIR** (band 4 verified as NIR: trees brighter than background). Bands 5–6 unused. |
| Labels | `../anns-clean/RESULT-90.zip` → `RESULT 136 +/<id>.gpkg` — 90 labeled tiles (IDs 136–225), MultiPolygon tree crowns, EPSG:32643, ~2,796 polygons. **file id = tile id.** |

⚠️ Do **not** use the per-tile `ndvi_*.shp` files — they are unreliable.

---

## Pipeline

```
build_dataset.py   rasterize gpkg -> binary mask, cut 1000² tiles into 256² patches (edge-anchored)
train.py           tile-level 80/20 split, UNet/ResNet-34, Dice+BCE, 40 epochs, save best.pt
evaluate.py        tune threshold + report IoU/Dice/precision/recall on val tiles
viz.py             save predictions.png (image | GT | TP/FP/FN overlay) on mixed-coverage patches
infer_all.py       run best.pt over ALL 644 tiles -> one merged shapefile
```

### Method details
- **Patches:** 256×256, edge-anchored so right/bottom strips aren't dropped → 1,424 patches.
- **Split:** by *tile* (not patch) to prevent leakage → 72 train / 18 val tiles.
- **Model:** `segmentation_models_pytorch` UNet, ResNet-34 encoder, ImageNet weights, `in_channels=4`, 1 output class.
- **Normalization:** per-channel mean/std computed from **train patches only**, saved to `out/norm.json`.
- **Augmentation (train only):** H/V flip, 90° rotations, brightness/contrast jitter.
- **Loss / optim:** Dice + BCE; AdamW lr=1e-3 wd=1e-4; cosine over 40 epochs; batch 16; AMP.
- **Selection:** best checkpoint by val IoU → `out/best.pt`. Threshold tuned on val (≈0.40).

---

## Performance (validation, 18 held-out tiles)

| Bands | IoU | Dice/F1 | Precision | Recall | Pixel acc |
|-------|-----|---------|-----------|--------|-----------|
| RGB (3) | 0.515 | 0.680 | 0.562 | 0.860 | 0.930 |
| **RGB+NIR (4)** | **0.516** | **0.681** | 0.557 | 0.874 | 0.929 |

**Key finding:** RGB+NIR ≈ RGB. NIR did not meaningfully help — the ceiling is
**annotation label noise**, not the input bands. High recall / lower precision
means the model over-predicts trees; many "false positives" are real but
unannotated crowns.

> ⚠️ This is a **validation** number. The val set was used for checkpoint
> selection *and* threshold tuning, so it is optimistic. There is **no held-out
> test set** yet — a true test IoU has not been measured. For a clean number, use
> a 3-way tile split (train/val/test) and report on the test tiles once.

---

## Outputs (`out/`, git-ignored — regenerate with the scripts)

| File | What |
|------|------|
| `best.pt` | trained model weights |
| `norm.json` | per-channel normalization stats (needed for inference) |
| `eval_metrics.json` / `best_metrics.json` | val metrics |
| `predictions.png` | qualitative overlay |
| `tree_predictions_all.shp` (+ `.zip`) | **merged shapefile, 22,317 crowns over 644 tiles, 13.1 km², EPSG:32643, cols [tile_id, area_m2]** |

Note: semantic-seg polygons **merge touching crowns** — they are canopy patches,
not guaranteed single trees. For per-tree instances use the DeepForest+SAM path.

---

## Quick start

```bash
cd /home/ubuntu/trees
python3 unet/build_dataset.py   # -> unet/data/
python3 unet/train.py           # -> unet/out/best.pt, norm.json, metrics
python3 unet/evaluate.py        # -> val metrics + predictions.png
python3 unet/infer_all.py       # -> unet/out/tree_predictions_all.shp
```

Requires: `torch` (CUDA), `segmentation-models-pytorch`, `albumentations`,
`rasterio`, `geopandas`, `shapely`. GPU: trains in ~7 min on a Tesla T4.
