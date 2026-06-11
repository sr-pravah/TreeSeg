# CONTEXT

Project background, data, and decisions for TreeSeg. For model usage see
`unet/README.md`; for runnable steps see the skills in `.claude/skills/`.

## Goal

Detect trees in high-resolution satellite tiles and produce **georeferenced
tree-crown polygons** in the source CRS (EPSG:32643, UTM 43N).

## Data layout (not committed — proprietary / large)

| Path | Detail |
|------|--------|
| `tiles/<id>/tile_r<row>_c<col>.tif` | 644 tiles, 1000×1000 px, **6-band uint8**, **0.3 m/px**, EPSG:32643 |
| bands | **1=R 2=G 3=B 4=NIR** (band 4 confirmed NIR: trees brighter than background); 5–6 unused |
| `anns-clean/RESULT-90.zip` | 90 labeled tiles (IDs 136–225), tree crowns as MultiPolygon GPKG. **file id = tile id.** Primary training labels. |
| `annotations/<id>.gpkg` | older 60-tile hand labels (IDs 1–79), rougher. Eval/calibration only. |
| `tiles/<id>/ndvi_*.shp` | **do not use** — unreliable NDVI polygons. |
| `weights/sam2.1_hiera_large.pt` | SAM2 weights for the DeepForest+SAM pipeline only. |

Both label sets are described by the labeler as "not super accurate" — treat as
noisy ground truth, not gold.

## Two approaches

### UNet (committed, `unet/`)
Semantic segmentation of canopy → polygons. Trained from scratch on the project's
own GPKG annotations; only external weight is an ImageNet ResNet-34 encoder
(swappable to `None`). Fast, simple, good canopy coverage. **Limitation:** touching
crowns merge into one polygon — canopy patches, not individual trees.

### DeepForest + SAM (scripts only, `pipeline/`)
DeepForest predicts tree boxes → SAM refines to masks → polygons. Aimed at
**per-tree instances**. Heavier; needs the SAM weights and a GPU.

## Key findings

- **NIR barely helps.** RGB+NIR IoU 0.516 vs RGB 0.515 — essentially tied. The
  ceiling is **label noise**, not spectral input. Improving GT quality is the real
  lever, not adding bands.
- **High recall, lower precision** — the UNet over-predicts trees; many "false
  positives" are real but unannotated crowns.
- **No test set yet.** Reported IoU is on the validation split, which was reused
  for checkpoint selection and threshold tuning, so it is optimistic. For an
  unbiased number, add a 3-way tile split and evaluate on held-out test tiles once.

## Conventions

- Split **by tile**, never by patch — patches from one tile in both train and val
  would leak.
- Per-channel normalization stats come from **train data only** (`unet/out/norm.json`)
  and must match the bands the model was trained on at inference time.
- All geospatial outputs stay in **EPSG:32643**.
