"""Overlay SAM masks (cyan) + annotator polys (red) on RGB for tile <id>."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import geopandas as gpd
from PIL import Image, ImageDraw
from rasterio.transform import rowcol

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb
from run_deepforest import stretch_contrast

ROOT = Path("/home/ubuntu/trees")


def draw_polys(img: Image.Image, gdf, transform, outline, fill, width=2):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for geom in gdf.geometry:
        if geom is None or geom.is_empty: continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for p in polys:
            xs, ys = p.exterior.coords.xy
            rows, cols = rowcol(transform, list(xs), list(ys))
            od.polygon(list(zip(cols, rows)), outline=outline + (255,),
                       fill=fill, width=width)
    img.paste(overlay, (0, 0), overlay)


def main(tile_id: str, score_thr: float = 0.15):
    tile_dir = ROOT / "tiles" / tile_id
    tif = next(tile_dir.glob("*.tif"))
    out_dir = ROOT / "outputs" / tile_id

    rgb, transform, _, _ = read_rgb(tif)
    rgb_b = stretch_contrast(rgb)
    masks = gpd.read_file(out_dir / "masks.geojson")
    masks = masks[masks.score >= score_thr]
    ann_path = ROOT / "annotations" / f"{tile_id}.gpkg"
    ann = gpd.read_file(ann_path) if ann_path.exists() else None

    img = Image.fromarray(rgb_b).convert("RGBA")
    # annotator red filled (low alpha)
    if ann is not None:
        draw_polys(img, ann, transform, outline=(255, 60, 60), fill=(255, 60, 60, 60), width=2)
    # SAM masks cyan filled
    draw_polys(img, masks, transform, outline=(0, 200, 220), fill=(0, 200, 220, 90), width=2)

    out_path = out_dir / f"masks_overlay_thr{score_thr:.2f}.png"
    img.convert("RGB").save(out_path)

    # zoom version
    if ann is not None and len(ann):
        u = ann.geometry.buffer(0).union_all()
        cx, cy = u.centroid.x, u.centroid.y
        from rasterio.transform import rowcol as rc
        r, c = rc(transform, cx, cy)
        W, H = img.size
        crop = img.crop((max(0, c - 300), max(0, r - 300),
                         min(W, c + 300), min(H, r + 300)))
        crop.convert("RGB").save(out_dir / f"masks_zoom_thr{score_thr:.2f}.png")

    print(f"[{tile_id}] {len(masks)} masks at thr>={score_thr}; wrote {out_path.name}")


if __name__ == "__main__":
    tile_id = sys.argv[1] if len(sys.argv) > 1 else "78"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    main(tile_id, thr)
