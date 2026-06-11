"""Run the trained UNet over ALL tiles and write one merged tree-crown shapefile."""
import glob, os, json, numpy as np, torch, rasterio
from rasterio.features import shapes as rio_shapes
import segmentation_models_pytorch as smp
import geopandas as gpd
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

ROOT = "/home/ubuntu/trees"; OUT = f"{ROOT}/unet/out"
PATCH = 256; STRIDE = 256
THR = json.load(open(f"{OUT}/eval_metrics.json"))["threshold"]
MIN_AREA_M2 = 2.0  # drop crowns smaller than this (noise); 0.3m px -> ~22 px
norm = json.load(open(f"{OUT}/norm.json"))
MEAN = np.array(norm["mean"], np.float32); STD = np.array(norm["std"], np.float32)
IN_CH = len(MEAN)
BANDS = list(range(1, IN_CH + 1))
device = "cuda" if torch.cuda.is_available() else "cpu"

model = smp.Unet("resnet34", encoder_weights=None, in_channels=IN_CH, classes=1).to(device)
model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=device)); model.eval()

def offsets(L):
    o = list(range(0, L - PATCH + 1, STRIDE))
    if not o: o = [0]
    if o[-1] != max(0, L - PATCH): o.append(max(0, L - PATCH))
    return o

@torch.no_grad()
def predict_tile(arr):
    C, H, W = arr.shape
    prob = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    batch, coords = [], []
    def flush():
        if not batch: return
        x = torch.from_numpy(np.stack(batch)).to(device)
        with torch.cuda.amp.autocast():
            p = torch.sigmoid(model(x)).cpu().numpy()[:, 0]
        for (r, c), pp in zip(coords, p):
            prob[r:r+PATCH, c:c+PATCH] += pp; cnt[r:r+PATCH, c:c+PATCH] += 1
        batch.clear(); coords.clear()
    for r in offsets(H):
        for c in offsets(W):
            patch = arr[:, r:r+PATCH, c:c+PATCH].astype(np.float32) / 255.0
            patch = ((patch.transpose(1, 2, 0) - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
            batch.append(patch); coords.append((r, c))
            if len(batch) == 16: flush()
    flush()
    return prob / np.maximum(cnt, 1)

tile_dirs = sorted(glob.glob(f"{ROOT}/tiles/*/"), key=lambda p: int(p.rstrip("/").split("/")[-1]))
all_geoms = []; crs = None; done = 0
for d in tile_dirs:
    tid = int(d.rstrip("/").split("/")[-1])
    tifs = glob.glob(d + "*.tif")
    if not tifs: continue
    with rasterio.open(tifs[0]) as src:
        if src.count < IN_CH: continue
        arr = src.read(BANDS); transform = src.transform; crs = src.crs
    prob = predict_tile(arr)
    mask = (prob > THR).astype(np.uint8)
    for geom, val in rio_shapes(mask, mask=mask.astype(bool), transform=transform):
        if val != 1: continue
        poly = shape(geom)
        if poly.area >= MIN_AREA_M2:
            all_geoms.append({"tile_id": tid, "area_m2": round(poly.area, 2), "geometry": poly})
    done += 1
    if done % 50 == 0: print(f"  {done} tiles, {len(all_geoms)} crowns so far")

gdf = gpd.GeoDataFrame(all_geoms, crs=crs)
out_shp = f"{OUT}/tree_predictions_all.shp"
gdf.to_file(out_shp)
print(f"\nTILES: {done} | TREE CROWNS: {len(gdf)} | total canopy: {gdf['area_m2'].sum():.0f} m^2")
print(f"saved -> {out_shp} (CRS {crs})")
