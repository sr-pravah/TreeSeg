"""Run DeepForest on one tile and produce:
- outputs/<tile_id>/boxes.geojson   (georeferenced bounding-box polygons)
- outputs/<tile_id>/overlay.png     (RGB with boxes + annotator polys for comparison)

Usage:
  python run_deepforest.py <tile_id>
  python run_deepforest.py 1
"""
from __future__ import annotations
import sys, os, glob, json
from pathlib import Path

import numpy as np
import geopandas as gpd
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb, box_to_geo_polygon

ROOT = Path("/home/ubuntu/trees")
TILES = ROOT / "tiles"
ANN = ROOT / "annotations"
OUT = ROOT / "outputs"


def load_deepforest(device: str | None = None):
    from deepforest import main as df_main
    m = df_main.deepforest()
    m.load_model("weecology/deepforest-tree")
    m.eval()
    if device is None:
        device = os.environ.get("TREE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and torch.cuda.is_available():
        m.model = m.model.cuda()
    else:
        m.model = m.model.cpu()
    print(f"[deepforest] device={device}")
    return m


def stretch_contrast(rgb: np.ndarray, pct=(2, 98)) -> np.ndarray:
    """Per-channel percentile stretch — handles dim satellite imagery without blowing out highlights.
    Computes percentiles on valid (non-zero) pixels only so nodata borders don't skew the range.
    """
    out = np.empty_like(rgb)
    valid = (rgb.sum(-1) > 0)
    for c in range(3):
        chan = rgb[..., c]
        if valid.any():
            lo, hi = np.percentile(chan[valid], pct)
        else:
            lo, hi = chan.min(), chan.max()
        if hi <= lo:
            out[..., c] = chan
            continue
        s = (chan.astype(np.float32) - lo) * (255.0 / (hi - lo))
        out[..., c] = np.clip(s, 0, 255).astype(np.uint8)
    out[~valid] = 0  # keep nodata as zero
    return out


def detect_tile(model, rgb: np.ndarray, patch_size: int = 400, patch_overlap: float = 0.25,
                stretch: bool = True):
    """Return DataFrame with xmin,ymin,xmax,ymax,score in pixel coords."""
    img = stretch_contrast(rgb) if stretch else rgb
    df = model.predict_tile(image=img, patch_size=patch_size, patch_overlap=patch_overlap)
    return df


def filter_nodata_boxes(df_boxes, rgb: np.ndarray, max_nodata_frac: float = 0.5):
    """Drop boxes whose interior is >max_nodata_frac nodata (zero in all 3 channels)."""
    if len(df_boxes) == 0:
        return df_boxes
    nodata = (rgb.sum(-1) == 0)
    keep = []
    for _, r in df_boxes.iterrows():
        x1, y1, x2, y2 = map(int, [r.xmin, r.ymin, r.xmax, r.ymax])
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(rgb.shape[1], x2); y2 = min(rgb.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            keep.append(False); continue
        frac = nodata[y1:y2, x1:x2].mean()
        keep.append(frac <= max_nodata_frac)
    return df_boxes[keep].reset_index(drop=True)


def draw_overlay(rgb: np.ndarray, boxes_df, ann_gdf, transform, out_png: Path):
    """Draw DF boxes (green) and annotator polygons (red) on the RGB image."""
    from rasterio.transform import rowcol
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img)

    # boxes are already in pixel coords
    for _, r in boxes_df.iterrows():
        draw.rectangle([r.xmin, r.ymin, r.xmax, r.ymax], outline=(0, 255, 0), width=2)

    # annotator polys are in world coords -> back to pixel
    if ann_gdf is not None and len(ann_gdf):
        for geom in ann_gdf.geometry:
            polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
            for p in polys:
                xs, ys = p.exterior.coords.xy
                rows, cols = rowcol(transform, list(xs), list(ys))
                pts = list(zip(cols, rows))
                draw.line(pts + [pts[0]], fill=(255, 0, 0), width=2)
    img.save(out_png)


def main(tile_id: str):
    tile_dir = TILES / tile_id
    tif = next(tile_dir.glob("*.tif"))
    out_dir = OUT / tile_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb, transform, crs_wkt, (h, w) = read_rgb(tif)
    print(f"[{tile_id}] tile {h}x{w}, running DeepForest...")

    model = load_deepforest()
    df_boxes = detect_tile(model, rgb)
    print(f"[{tile_id}] {len(df_boxes)} raw boxes")
    df_boxes = filter_nodata_boxes(df_boxes, rgb)
    print(f"[{tile_id}] {len(df_boxes)} after nodata filter")

    # Build GeoDataFrame of box polygons
    geoms = [box_to_geo_polygon(r.xmin, r.ymin, r.xmax, r.ymax, transform)
             for _, r in df_boxes.iterrows()]
    gdf = gpd.GeoDataFrame(
        df_boxes[["score", "label"]].copy() if "label" in df_boxes.columns else df_boxes[["score"]].copy(),
        geometry=geoms, crs=crs_wkt,
    )
    gdf.to_file(out_dir / "boxes.geojson", driver="GeoJSON")

    # Overlay vs annotator polys
    ann_gdf = None
    ann_path = ANN / f"{tile_id}.gpkg"
    if ann_path.exists():
        ann_gdf = gpd.read_file(ann_path)
    draw_overlay(rgb, df_boxes, ann_gdf, transform, out_dir / "overlay.png")
    print(f"[{tile_id}] wrote {out_dir}/boxes.geojson and overlay.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
