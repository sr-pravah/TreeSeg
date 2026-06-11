"""Rasterize tree-crown polygons into masks and cut tiles into 256x256 patches."""
import glob, os, numpy as np, rasterio
from rasterio.features import rasterize
import geopandas as gpd

ROOT = "/home/ubuntu/trees"
ANNDIR = os.path.join(ROOT, "anns-clean/extracted/RESULT 136 +")
OUT = os.path.join(ROOT, "unet/data")
PATCH = 256
STRIDE = 256  # non-overlapping

os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
os.makedirs(os.path.join(OUT, "mask"), exist_ok=True)

ann_files = sorted(glob.glob(ANNDIR + "/*.gpkg"), key=lambda p: int(os.path.basename(p)[:-5]))
manifest = []  # (patch_name, tile_id)
n_patch = 0
pos_pix = tot_pix = 0

for f in ann_files:
    tid = int(os.path.basename(f)[:-5])
    tifs = glob.glob(f"{ROOT}/tiles/{tid}/*.tif")
    if not tifs:
        continue
    with rasterio.open(tifs[0]) as src:
        img = src.read([1, 2, 3, 4])  # R,G,B,NIR -> (4,H,W) uint8
        transform, H, W = src.transform, src.height, src.width
    g = gpd.read_file(f)
    shapes = [(geom, 1) for geom in g.geometry if geom is not None and not geom.is_empty]
    mask = rasterize(shapes, out_shape=(H, W), transform=transform,
                     fill=0, dtype="uint8") if shapes else np.zeros((H, W), "uint8")

    def offsets(L):
        offs = list(range(0, L - PATCH + 1, STRIDE))
        if offs[-1] != L - PATCH:
            offs.append(L - PATCH)  # edge-anchored patch for full coverage
        return offs
    for r in offsets(H):
        for c in offsets(W):
            im = img[:, r:r+PATCH, c:c+PATCH]
            mk = mask[r:r+PATCH, c:c+PATCH]
            name = f"t{tid}_r{r}_c{c}"
            np.save(os.path.join(OUT, "img", name + ".npy"), im)
            np.save(os.path.join(OUT, "mask", name + ".npy"), mk)
            manifest.append((name, tid))
            n_patch += 1
            pos_pix += int(mk.sum()); tot_pix += mk.size

with open(os.path.join(OUT, "manifest.csv"), "w") as fh:
    fh.write("name,tile_id\n")
    for name, tid in manifest:
        fh.write(f"{name},{tid}\n")

print(f"tiles processed: {len(set(t for _,t in manifest))}")
print(f"patches: {n_patch}")
print(f"positive pixel fraction (tree): {pos_pix/tot_pix:.4f}")
