"""Build a high-quality review panel for one tile:
- left:  RGB only (full res)
- mid:   RGB + DeepForest boxes (green)
- right: RGB + annotator polygons (red filled, alpha)
Also saves a 400px zoom crop of a region with both.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
from PIL import Image, ImageDraw
from rasterio.transform import rowcol

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb

ROOT = Path("/home/ubuntu/trees")


def draw_boxes(img: Image.Image, boxes_gdf, transform, color=(0, 255, 0), width=2):
    """boxes_gdf is in world coords; convert to pixel."""
    draw = ImageDraw.Draw(img)
    for geom in boxes_gdf.geometry:
        minx, miny, maxx, maxy = geom.bounds
        rows, cols = rowcol(transform, [minx, maxx], [maxy, miny])  # note: y axis flip
        r1, r2 = sorted(rows); c1, c2 = sorted(cols)
        draw.rectangle([c1, r1, c2, r2], outline=color, width=width)


def draw_polys(img: Image.Image, gdf, transform, outline=(255, 60, 60), width=2, fill=None):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for geom in gdf.geometry:
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for p in polys:
            xs, ys = p.exterior.coords.xy
            rows, cols = rowcol(transform, list(xs), list(ys))
            pts = list(zip(cols, rows))
            if fill is not None:
                od.polygon(pts, outline=outline + (255,), fill=fill, width=width)
            else:
                od.line(pts + [pts[0]], fill=outline + (255,), width=width)
    img.paste(overlay, (0, 0), overlay)


def main(tile_id: str):
    tile_dir = ROOT / "tiles" / tile_id
    tif = next(tile_dir.glob("*.tif"))
    out_dir = ROOT / "outputs" / tile_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb, transform, _, _ = read_rgb(tif)
    boxes = gpd.read_file(out_dir / "boxes.geojson")
    ann_path = ROOT / "annotations" / f"{tile_id}.gpkg"
    ann = gpd.read_file(ann_path) if ann_path.exists() else None

    # Brighten image for visibility (it's quite dark)
    def brighten(arr, gain=1.4):
        return np.clip(arr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    rgb_b = brighten(rgb)

    base = Image.fromarray(rgb_b).convert("RGBA")
    df_img = base.copy(); draw_boxes(df_img, boxes, transform, width=3)
    ann_img = base.copy()
    if ann is not None:
        draw_polys(ann_img, ann, transform, outline=(255, 50, 50), fill=(255, 50, 50, 70), width=2)
    both = df_img.copy()
    if ann is not None:
        draw_polys(both, ann, transform, outline=(255, 50, 50), fill=(255, 50, 50, 60), width=2)

    # 3-panel side-by-side (full res)
    W, H = base.size
    panel = Image.new("RGB", (W * 3 + 20, H), (15, 15, 15))
    panel.paste(base.convert("RGB"), (0, 0))
    panel.paste(df_img.convert("RGB"), (W + 10, 0))
    panel.paste(ann_img.convert("RGB"), (W * 2 + 20, 0))
    panel.save(out_dir / "panel.png")

    # Both overlaid, half-res for review
    both.convert("RGB").resize((W // 2, H // 2)).save(out_dir / "both.png")

    # Zoom crop centered on a dense area — find the largest annotator poly cluster
    if ann is not None and len(ann):
        # buffer(0) repairs self-intersections so union_all doesn't throw
        cleaned = ann.geometry.buffer(0)
        u = cleaned.union_all()
        cx, cy = u.centroid.x, u.centroid.y
        from rasterio.transform import rowcol as rc
        r, c = rc(transform, cx, cy)
        crop = both.crop((max(0, c - 300), max(0, r - 300),
                          min(W, c + 300), min(H, r + 300)))
        crop.convert("RGB").save(out_dir / "zoom.png")

    print(f"[{tile_id}] wrote panel.png, both.png, zoom.png in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
