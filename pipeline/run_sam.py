"""SAM 2.1 mask refinement.

Reads <tile_id>/boxes.geojson, prompts SAM2 with each box → instance masks → vectorizes
to georeferenced polygons. Writes masks.geojson with one Polygon per detected tree.
"""
from __future__ import annotations
import sys, os
from pathlib import Path

import numpy as np
import geopandas as gpd
import torch
from rasterio.transform import rowcol
from rasterio.features import shapes
from shapely.geometry import shape as shp_shape

sys.path.insert(0, str(Path(__file__).parent))
from io_utils import read_rgb
from run_deepforest import stretch_contrast

ROOT = Path("/home/ubuntu/trees")
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM_CKPT = str(ROOT / "weights" / "sam2.1_hiera_large.pt")


def load_predictor(device: str | None = None):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if device is None:
        device = os.environ.get("TREE_DEVICE",
                                "cuda" if torch.cuda.is_available() else "cpu")
    model = build_sam2(SAM_CFG, SAM_CKPT, device=device)
    print(f"[sam2] loaded hiera-large on {device}")
    return SAM2ImagePredictor(model)


def box_world_to_pixel(geom, transform, h, w):
    minx, miny, maxx, maxy = geom.bounds
    rows, cols = rowcol(transform, [minx, maxx], [maxy, miny])
    r1, r2 = sorted(rows); c1, c2 = sorted(cols)
    return [max(0, c1), max(0, r1), min(w, c2), min(h, r2)]


def mask_to_poly(mask: np.ndarray, transform, min_area_px: int = 30):
    """Vectorize a binary mask -> largest connected polygon (in world coords)."""
    polys = []
    for geom, val in shapes(mask.astype(np.uint8), mask=mask.astype(bool), transform=transform):
        if val != 1: continue
        s = shp_shape(geom)
        # area in m² -> back to pixels using transform pixel size
        ps = abs(transform.a) * abs(transform.e)
        if s.area / ps < min_area_px: continue
        polys.append(s)
    if not polys:
        return None
    return max(polys, key=lambda p: p.area)


def main(tile_id: str):
    tile_dir = ROOT / "tiles" / tile_id
    tif = next(tile_dir.glob("*.tif"))
    out_dir = ROOT / "outputs" / tile_id
    boxes_path = out_dir / "boxes.geojson"
    if not boxes_path.exists():
        sys.exit(f"Run run_deepforest.py {tile_id} first")

    rgb, transform, crs_wkt, (h, w) = read_rgb(tif)
    rgb_b = stretch_contrast(rgb)
    boxes = gpd.read_file(boxes_path)

    predictor = load_predictor()
    predictor.set_image(rgb_b)

    pixel_boxes = np.array(
        [box_world_to_pixel(g, transform, h, w) for g in boxes.geometry],
        dtype=np.float32,
    )
    print(f"[{tile_id}] running SAM on {len(pixel_boxes)} boxes...")

    # SAM2 supports batched box prompts
    with torch.inference_mode():
        masks, ious, _ = predictor.predict(
            box=pixel_boxes if len(pixel_boxes) else None,
            multimask_output=False,
        )
    # shapes: masks (N, 1, H, W) or (1, H, W) if 1 box
    if masks.ndim == 3:
        masks = masks[None, ...]
    masks = masks.squeeze(1).astype(bool)  # (N, H, W)
    print(f"[{tile_id}] got {len(masks)} masks")

    polys, scores, ious_out = [], [], []
    for i, m in enumerate(masks):
        p = mask_to_poly(m, transform)
        if p is None: continue
        polys.append(p)
        scores.append(float(boxes.iloc[i].score))
        ious_out.append(float(ious[i]) if hasattr(ious, "__len__") else float(ious))

    gdf = gpd.GeoDataFrame({"score": scores, "sam_iou": ious_out}, geometry=polys, crs=crs_wkt)
    gdf.to_file(out_dir / "masks.geojson", driver="GeoJSON")
    print(f"[{tile_id}] wrote {len(gdf)} masks to {out_dir/'masks.geojson'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "78")
