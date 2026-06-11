"""Render the same tile at multiple confidence thresholds side-by-side."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import geopandas as gpd
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import rowcol

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb
from run_deepforest import stretch_contrast

ROOT = Path("/home/ubuntu/trees")


def draw_for(rgb_bright: np.ndarray, boxes_gdf, ann_gdf, transform, score_thr: float) -> Image.Image:
    img = Image.fromarray(rgb_bright).convert("RGBA")

    # annotator: red filled
    if ann_gdf is not None:
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for geom in ann_gdf.geometry:
            polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
            for p in polys:
                xs, ys = p.exterior.coords.xy
                rows, cols = rowcol(transform, list(xs), list(ys))
                od.polygon(list(zip(cols, rows)), outline=(255, 60, 60, 255), fill=(255, 60, 60, 80), width=2)
        img.paste(overlay, (0, 0), overlay)

    sub = boxes_gdf[boxes_gdf.score >= score_thr]
    d = ImageDraw.Draw(img)
    for geom in sub.geometry:
        minx, miny, maxx, maxy = geom.bounds
        rows, cols = rowcol(transform, [minx, maxx], [maxy, miny])
        r1, r2 = sorted(rows); c1, c2 = sorted(cols)
        d.rectangle([c1, r1, c2, r2], outline=(0, 255, 0, 255), width=3)

    d.rectangle([0, 0, 360, 40], fill=(0, 0, 0, 200))
    d.text((10, 8), f"thr={score_thr:.2f}  n={len(sub)}", fill=(255, 255, 255, 255))
    return img.convert("RGB")


def main(tile_id: str):
    tile_dir = ROOT / "tiles" / tile_id
    tif = next(tile_dir.glob("*.tif"))
    out_dir = ROOT / "outputs" / tile_id

    rgb, transform, _, _ = read_rgb(tif)
    rgb_b = stretch_contrast(rgb)
    boxes = gpd.read_file(out_dir / "boxes.geojson")
    ann_path = ROOT / "annotations" / f"{tile_id}.gpkg"
    ann = gpd.read_file(ann_path) if ann_path.exists() else None

    thrs = [0.15, 0.25, 0.35]
    imgs = [draw_for(rgb_b, boxes, ann, transform, t) for t in thrs]
    W, H = imgs[0].size
    panel = Image.new("RGB", (W * len(thrs) + 20 * (len(thrs) - 1), H), (15, 15, 15))
    for i, im in enumerate(imgs):
        panel.paste(im, (i * (W + 20), 0))
    panel.save(out_dir / "score_sweep.png")
    # half-size for quick view
    panel.resize((panel.width // 2, panel.height // 2)).save(out_dir / "score_sweep_half.png")
    print(f"[{tile_id}] wrote score_sweep.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
