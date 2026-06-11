"""Train a UNet for tree-crown segmentation, then evaluate on a held-out tile split."""
import os, csv, json, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A

ROOT = "/home/ubuntu/trees/unet"
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out"); os.makedirs(OUT, exist_ok=True)
SEED = 42
EPOCHS = 40
BATCH = 16
LR = 1e-3
IN_CH = 4  # R,G,B,NIR

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- tile-level split (no patch leakage across train/val) ----
rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.csv"))))
tiles = sorted({r["tile_id"] for r in rows}, key=int)
rng = random.Random(SEED); rng.shuffle(tiles)
n_val = max(1, int(round(len(tiles) * 0.2)))
val_tiles = set(tiles[:n_val]); train_tiles = set(tiles[n_val:])
train_rows = [r for r in rows if r["tile_id"] in train_tiles]
val_rows = [r for r in rows if r["tile_id"] in val_tiles]
print(f"tiles: {len(train_tiles)} train / {len(val_tiles)} val | "
      f"patches: {len(train_rows)} train / {len(val_rows)} val")

# per-channel normalization stats computed from TRAIN patches only (4 bands, [0,1])
_s = _ss = _n = 0
for r in train_rows:
    a = np.load(f"{DATA}/img/{r['name']}.npy").astype(np.float64) / 255.0
    _s += a.sum((1, 2)); _ss += (a ** 2).sum((1, 2)); _n += a.shape[1] * a.shape[2]
MEAN = (_s / _n).astype(np.float32)
STD = np.sqrt(_ss / _n - (_s / _n) ** 2).astype(np.float32)
json.dump({"mean": MEAN.tolist(), "std": STD.tolist()}, open(os.path.join(OUT, "norm.json"), "w"))
print("norm mean", MEAN.round(3), "std", STD.round(3))
IMAGENET_MEAN, IMAGENET_STD = MEAN, STD  # reuse names below

train_aug = A.Compose([
    A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
])

class TreeDS(Dataset):
    def __init__(self, rows, aug=None):
        self.rows = rows; self.aug = aug
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        n = self.rows[i]["name"]
        img = np.load(f"{DATA}/img/{n}.npy").transpose(1, 2, 0)  # HWC uint8
        mask = np.load(f"{DATA}/mask/{n}.npy").astype(np.float32)  # HW
        if self.aug:
            a = self.aug(image=img, mask=mask); img, mask = a["image"], a["mask"]
        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = torch.from_numpy(img.transpose(2, 0, 1).copy())
        mask = torch.from_numpy(mask).unsqueeze(0)
        return img, mask

train_dl = DataLoader(TreeDS(train_rows, train_aug), batch_size=BATCH, shuffle=True,
                      num_workers=4, pin_memory=True, drop_last=True)
val_dl = DataLoader(TreeDS(val_rows), batch_size=BATCH, shuffle=False, num_workers=4)

model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                 in_channels=IN_CH, classes=1).to(device)
dice_loss = smp.losses.DiceLoss(mode="binary")
bce = nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.cuda.amp.GradScaler()

@torch.no_grad()
def evaluate(dl, thr=0.5):
    model.eval()
    tp = fp = fn = tn = 0
    for img, mask in dl:
        img = img.to(device)
        with torch.cuda.amp.autocast():
            pred = torch.sigmoid(model(img)).cpu()
        p = (pred > thr).float(); m = mask
        tp += float((p * m).sum()); fp += float((p * (1 - m)).sum())
        fn += float(((1 - p) * m).sum()); tn += float(((1 - p) * (1 - m)).sum())
    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    prec = tp / (tp + fp + eps); rec = tp / (tp + fn + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return dict(iou=iou, dice=dice, precision=prec, recall=rec, accuracy=acc)

best_iou = -1; history = []
for ep in range(1, EPOCHS + 1):
    model.train(); tot = 0
    for img, mask in train_dl:
        img, mask = img.to(device), mask.to(device)
        opt.zero_grad()
        with torch.cuda.amp.autocast():
            out = model(img)
            loss = dice_loss(out, mask) + bce(out, mask)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * img.size(0)
    sched.step()
    tr_loss = tot / len(train_dl.dataset)
    m = evaluate(val_dl)
    history.append(dict(epoch=ep, train_loss=tr_loss, **m))
    print(f"ep{ep:02d} loss{tr_loss:.4f} | val IoU {m['iou']:.4f} Dice {m['dice']:.4f} "
          f"P {m['precision']:.4f} R {m['recall']:.4f}")
    if m["iou"] > best_iou:
        best_iou = m["iou"]
        torch.save(model.state_dict(), os.path.join(OUT, "best.pt"))
        json.dump({"epoch": ep, **m}, open(os.path.join(OUT, "best_metrics.json"), "w"), indent=2)

json.dump(history, open(os.path.join(OUT, "history.json"), "w"), indent=2)
json.dump(sorted(val_tiles, key=int), open(os.path.join(OUT, "val_tiles.json"), "w"))
print(f"\nBEST val IoU {best_iou:.4f} -> {OUT}/best.pt")
