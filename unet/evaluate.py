"""Load best UNet, report metrics, and save prediction visualizations on val tiles."""
import os, json, csv, numpy as np, torch
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/ubuntu/trees/unet"; DATA = f"{ROOT}/data"; OUT = f"{ROOT}/out"
norm = json.load(open(f"{OUT}/norm.json"))
MEAN = np.array(norm["mean"], np.float32); STD = np.array(norm["std"], np.float32)
IN_CH = len(MEAN)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = smp.Unet("resnet34", encoder_weights=None, in_channels=IN_CH, classes=1).to(device)
model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=device)); model.eval()

val_tiles = set(map(str, json.load(open(f"{OUT}/val_tiles.json"))))
rows = [r for r in csv.DictReader(open(f"{DATA}/manifest.csv")) if r["tile_id"] in val_tiles]

def load(n):
    img = np.load(f"{DATA}/img/{n}.npy").transpose(1, 2, 0).astype(np.float32) / 255.0
    x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0)
    m = np.load(f"{DATA}/mask/{n}.npy")
    return img, x, m

# sweep thresholds for best Dice
@torch.no_grad()
def sweep():
    thrs = np.arange(0.3, 0.71, 0.05)
    agg = {t: [0, 0, 0] for t in thrs}  # tp, fp, fn
    preds = {}
    for r in rows:
        _, x, m = load(r["name"])
        p = torch.sigmoid(model(x.to(device)))[0, 0].cpu().numpy()
        preds[r["name"]] = (p, m)
        for t in thrs:
            b = (p > t).astype(np.uint8)
            agg[t][0] += int((b * m).sum()); agg[t][1] += int((b * (1 - m)).sum())
            agg[t][2] += int(((1 - b) * m).sum())
    best_t, best_d = 0.5, -1
    for t in thrs:
        tp, fp, fn = agg[t]; d = 2 * tp / (2 * tp + fp + fn + 1e-7)
        if d > best_d: best_d, best_t = d, t
    return best_t, preds

thr, preds = sweep()
tp = fp = fn = tn = 0
for p, m in preds.values():
    b = (p > thr).astype(np.uint8)
    tp += int((b * m).sum()); fp += int((b * (1 - m)).sum())
    fn += int(((1 - b) * m).sum()); tn += int(((1 - b) * (1 - m)).sum())
eps = 1e-7
metrics = dict(threshold=float(thr),
               iou=tp/(tp+fp+fn+eps), dice=2*tp/(2*tp+fp+fn+eps),
               precision=tp/(tp+fp+eps), recall=tp/(tp+fn+eps),
               accuracy=(tp+tn)/(tp+tn+fp+fn+eps))
json.dump(metrics, open(f"{OUT}/eval_metrics.json", "w"), indent=2)
print("VAL METRICS (tuned thr={:.2f}):".format(thr))
for k, v in metrics.items():
    if k != "threshold": print(f"  {k:10s} {v:.4f}")

# visualize 6 patches with most trees
vis = sorted(preds.items(), key=lambda kv: kv[1][1].sum(), reverse=True)[:6]
fig, ax = plt.subplots(len(vis), 3, figsize=(9, 3 * len(vis)))
for i, (n, (p, m)) in enumerate(vis):
    img = np.load(f"{DATA}/img/{n}.npy").transpose(1, 2, 0)
    ax[i, 0].imshow(img); ax[i, 0].set_title(f"{n} image")
    ax[i, 1].imshow(m, cmap="Greens"); ax[i, 1].set_title("ground truth")
    ax[i, 2].imshow((p > thr), cmap="Greens"); ax[i, 2].set_title("prediction")
    for j in range(3): ax[i, j].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/predictions.png", dpi=90)
print(f"\nsaved {OUT}/predictions.png and {OUT}/eval_metrics.json")
