---
name: infer-tree-unet
description: Run the trained tree-crown UNet over satellite tiles and export georeferenced tree polygons as one merged shapefile. Use when the user wants predictions/inference, a tree-crown shapefile, canopy polygons, or to apply best.pt to all tiles.
---

# Inference -> merged tree-crown shapefile

Applies the trained UNet (`unet/out/best.pt`) to every tile and writes a single
georeferenced shapefile of tree-crown polygons. Full context: `unet/README.md`.

## Preconditions
- Run from the repo root (dir containing `unet/` and `tiles/`).
- Required model artifacts (produced by `retrain-tree-unet`):
  - `unet/out/best.pt` — trained weights
  - `unet/out/norm.json` — per-channel normalization stats
  - `unet/out/eval_metrics.json` — supplies the tuned threshold
  If `best.pt` is missing, run the **retrain-tree-unet** skill first.
- Deps: `torch`+CUDA, `segmentation-models-pytorch`, `rasterio`, `geopandas`, `shapely`.

## Steps

1. **Run inference over all tiles:**
   ```bash
   python3 unet/infer_all.py 2>&1 | tee unet/infer_all.log
   ```
   It sliding-windows 256² patches over each `tiles/<id>/*.tif`, averages
   overlaps, thresholds (`out/eval_metrics.json`), polygonizes, drops crowns
   `< 2 m²`, and merges everything into one GeoDataFrame.

   Long run (644 tiles) — launch in background and wait for the final
   `saved -> ...` line if needed.

2. **Output:** `unet/out/tree_predictions_all.shp` (+ `.shx/.dbf/.prj/.cpg`),
   EPSG:32643, columns `[tile_id, area_m2]`. Baseline: ~22,317 crowns, ~13.1 km².

3. **Validate:**
   ```bash
   python3 -c "import geopandas as g; d=g.read_file('unet/out/tree_predictions_all.shp'); \
print(len(d),'crowns |',d.tile_id.nunique(),'tiles |',round(d.area_m2.sum()/1e6,1),'km2 |',d.crs)"
   ```

4. **(Optional) zip all parts into one folder for sharing:**
   ```bash
   cd unet/out && mkdir -p tree_predictions_all && \
     cp tree_predictions_all.{shp,shx,dbf,prj,cpg} tree_predictions_all/ && \
     zip -j tree_predictions_all.zip tree_predictions_all/* && cd -
   ```

## Knobs (edit `unet/infer_all.py`)
- `THR` — read from eval_metrics by default; override to trade precision/recall.
- `MIN_AREA_M2` — minimum crown area (default 2.0) to suppress speckle.
- `BANDS` — derived from `norm.json` length; must match what the model was trained on.

## Notes / gotchas
- Semantic segmentation **merges touching crowns** into one polygon — these are
  canopy patches, not guaranteed individual trees. For per-tree instances use the
  DeepForest+SAM pipeline in `pipeline/`.
- `norm.json` must match the bands `best.pt` was trained on, or predictions degrade.
- To run on a subset, point the tile glob in `infer_all.py` at specific ids.
