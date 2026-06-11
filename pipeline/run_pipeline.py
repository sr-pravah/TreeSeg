"""End-to-end batch: DeepForest -> SAM2 -> per-tile masks.geojson + merged trees_all.geojson.

Usage:
  python run_pipeline.py                # all 644 tiles
  python run_pipeline.py 1 78 200       # specific tile IDs
  python run_pipeline.py --score 0.15   # confidence threshold
  python run_pipeline.py --skip-existing
"""
from __future__ import annotations
import sys, os, argparse, time, traceback
from pathlib import Path

import numpy as np
import geopandas as gpd
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb, box_to_geo_polygon
from run_deepforest import (
    load_deepforest, detect_tile, filter_nodata_boxes, stretch_contrast,
)
from run_sam import load_predictor, box_world_to_pixel, mask_to_poly

ROOT = Path("/home/ubuntu/trees")


def process_one(tile_id: str, df_model, sam, score_thr: float,
                patch_size: int, skip_existing: bool) -> int:
    tile_dir = ROOT / "tiles" / tile_id
    tifs = list(tile_dir.glob("*.tif"))
    if not tifs:
        print(f"[{tile_id}] no tif, skip"); return 0
    out_dir = ROOT / "outputs" / tile_id
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_out = out_dir / "masks.geojson"
    if skip_existing and masks_out.exists():
        print(f"[{tile_id}] exists, skip"); return -1

    rgb, transform, crs_wkt, (h, w) = read_rgb(tifs[0])
    rgb_b = stretch_contrast(rgb)

    df_boxes = detect_tile(df_model, rgb, patch_size=patch_size)
    df_boxes = filter_nodata_boxes(df_boxes, rgb)
    df_boxes = df_boxes[df_boxes.score >= score_thr].reset_index(drop=True)
    if len(df_boxes) == 0:
        gpd.GeoDataFrame({"score": [], "sam_iou": []}, geometry=[], crs=crs_wkt).to_file(
            masks_out, driver="GeoJSON")
        print(f"[{tile_id}] 0 boxes -> empty masks.geojson")
        return 0

    sam.set_image(rgb_b)
    pixel_boxes = np.array(
        [[max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
         for x1, y1, x2, y2 in df_boxes[["xmin", "ymin", "xmax", "ymax"]].to_numpy()],
        dtype=np.float32,
    )
    with torch.inference_mode():
        masks, ious, _ = sam.predict(box=pixel_boxes, multimask_output=False)
    if masks.ndim == 3:
        masks = masks[None, ...]
    masks = masks.squeeze(1).astype(bool)
    ious = np.atleast_1d(ious).reshape(-1)

    polys, scores, ious_kept = [], [], []
    for i, m in enumerate(masks):
        p = mask_to_poly(m, transform)
        if p is None: continue
        polys.append(p)
        scores.append(float(df_boxes.iloc[i].score))
        ious_kept.append(float(ious[i]))

    gdf = gpd.GeoDataFrame(
        {"score": scores, "sam_iou": ious_kept, "tile_id": [tile_id] * len(polys)},
        geometry=polys, crs=crs_wkt,
    )
    gdf.to_file(masks_out, driver="GeoJSON")
    return len(gdf)


def merge_outputs(out_path: Path):
    parts = []
    for f in sorted((ROOT / "outputs").glob("*/masks.geojson")):
        try:
            g = gpd.read_file(f)
            if len(g) == 0: continue
            if "tile_id" not in g.columns:
                g["tile_id"] = f.parent.name
            parts.append(g)
        except Exception as e:
            print(f"merge: skip {f}: {e}")
    if not parts:
        print("nothing to merge"); return
    merged = pd.concat(parts, ignore_index=True)
    merged = gpd.GeoDataFrame(merged, crs=parts[0].crs)
    merged.to_file(out_path, driver="GeoJSON")
    print(f"merged {len(merged)} trees from {len(parts)} tiles -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile_ids", nargs="*", help="empty = all 644")
    ap.add_argument("--score", type=float, default=0.15)
    ap.add_argument("--patch", type=int, default=400)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    if args.tile_ids:
        tile_ids = args.tile_ids
    else:
        tile_ids = sorted([d.name for d in (ROOT / "tiles").iterdir() if d.is_dir() and d.name.isdigit()],
                          key=int)
    print(f"Processing {len(tile_ids)} tiles, score>={args.score}, patch={args.patch}")

    df_model = load_deepforest()
    sam = load_predictor()

    t0 = time.time()
    counts = []
    for i, tid in enumerate(tile_ids):
        try:
            n = process_one(tid, df_model, sam, args.score, args.patch, args.skip_existing)
            counts.append((tid, n))
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(tile_ids) - i - 1) / max(rate, 1e-6)
            print(f"[{i+1}/{len(tile_ids)}] tile={tid:>4} masks={n:>4}  "
                  f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")
        except Exception:
            traceback.print_exc()
            counts.append((tid, -2))

    if not args.no_merge:
        merge_outputs(ROOT / "outputs" / "trees_all.geojson")
    pd.DataFrame(counts, columns=["tile_id", "n_masks"]).to_csv(
        ROOT / "outputs" / "_counts.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
