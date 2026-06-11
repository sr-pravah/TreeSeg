# TreeSeg

Tree-crown detection on 0.3 m satellite tiles (EPSG:32643). Two approaches live
here:

1. **UNet semantic segmentation** (`unet/`) — the trained baseline in this repo.
   Detects tree canopy and exports georeferenced crown polygons. **Start here.**
2. **DeepForest + SAM instance pipeline** (`pipeline/`) — boxes → mask refinement,
   for separating individual trees (scripts only; weights/data not committed).

See **[CONTEXT.md](CONTEXT.md)** for project background and decisions, and
**[unet/README.md](unet/README.md)** for the model details.

## What's in the box

| Path | Contents |
|------|----------|
| `unet/*.py` | dataset build, train, evaluate, viz, all-tile inference |
| `unet/README.md` | full model docs + performance |
| `unet/out/*.json`, `predictions.png` | metrics + qualitative result |
| `.claude/skills/` | `retrain-tree-unet`, `infer-tree-unet` runnable skills |
| `pipeline/*.py` | DeepForest+SAM scripts |

> **Not committed** (too large / data): `tiles/`, `tiles.zip`, `weights/`,
> `outputs/`, `unet/data/`, `unet/out/best.pt`, the merged shapefile. See
> `.gitignore`. Regenerate with the scripts below; layout in `unet/README.md`.

## Quick start

```bash
# train (needs tiles/ + anns-clean/RESULT-90.zip in place)
python3 unet/build_dataset.py
python3 unet/train.py
python3 unet/evaluate.py

# inference -> one merged tree-crown shapefile
python3 unet/infer_all.py    # -> unet/out/tree_predictions_all.shp
```

Or invoke the skills: **retrain-tree-unet** and **infer-tree-unet**.

## Performance (validation)

UNet RGB+NIR: **IoU 0.516 · Dice/F1 0.681 · precision 0.557 · recall 0.874**.
NIR ≈ RGB — the ceiling is annotation label noise, not the bands. No held-out
**test** set yet (val is optimistic; it drove checkpoint + threshold selection).

## Requirements

`torch` (CUDA), `segmentation-models-pytorch`, `albumentations`, `rasterio`,
`geopandas`, `shapely`. Trains in ~7 min on a Tesla T4.
