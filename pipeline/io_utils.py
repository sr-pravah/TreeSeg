"""Tile I/O helpers — read 6-band uint8 GeoTIFF as RGB, write georeferenced polygons."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

# Band order in source TIFs (1-indexed): 1=Blue, 2=Green, 3=Red, 4=NIR, 5=?, 6=?
# Visual inspection confirmed [3,2,1] yields natural-color RGB.
RGB_BANDS = (3, 2, 1)


def read_rgb(tif_path: str | Path) -> tuple[np.ndarray, Affine, str, tuple[int, int]]:
    """Return (rgb_uint8 HxWx3, transform, crs_wkt, (height,width))."""
    with rasterio.open(tif_path) as src:
        rgb = np.stack([src.read(b) for b in RGB_BANDS], axis=-1)
        return rgb, src.transform, src.crs.to_wkt(), (src.height, src.width)


def pixels_to_world(xs_px: np.ndarray, ys_px: np.ndarray, transform: Affine):
    """Vectorized pixel (col,row) -> world (x,y)."""
    a, b, c, d, e, f = transform.a, transform.b, transform.c, transform.d, transform.e, transform.f
    xw = a * xs_px + b * ys_px + c
    yw = d * xs_px + e * ys_px + f
    return xw, yw


def box_to_geo_polygon(xmin, ymin, xmax, ymax, transform: Affine):
    """Convert pixel-coord box (x=col, y=row) to a shapely geographic Polygon."""
    from shapely.geometry import Polygon
    corners_px = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    xw, yw = pixels_to_world(corners_px[:, 0], corners_px[:, 1], transform)
    return Polygon(list(zip(xw, yw)))


def mask_to_geo_polygons(mask: np.ndarray, transform: Affine, min_area_px: int = 30):
    """Vectorize a binary uint8 mask into one or more shapely Polygons in geographic coords."""
    from rasterio.features import shapes
    from shapely.geometry import shape
    polys = []
    for geom, val in shapes(mask.astype(np.uint8), mask=mask.astype(bool), transform=transform):
        if val != 1:
            continue
        s = shape(geom)
        # area in m^2 — at 0.3 m/px, min_area_px*0.09 is m^2; but we keep px units via /transform.a**2
        if s.area / (abs(transform.a) ** 2) < min_area_px:
            continue
        polys.append(s)
    return polys
