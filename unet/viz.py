"""Visualize predictions on mixed-coverage val patches with TP/FP/FN error overlay."""
import os, json, csv, numpy as np, torch
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT="/home/ubuntu/trees/unet"; DATA=f"{ROOT}/data"; OUT=f"{ROOT}/out"
import json as _j; _n=_j.load(open(f"{OUT}/norm.json")); MEAN=np.array(_n["mean"],np.float32); STD=np.array(_n["std"],np.float32); INCH=len(MEAN)
dev="cuda" if torch.cuda.is_available() else "cpu"
thr=json.load(open(f"{OUT}/eval_metrics.json"))["threshold"]
model=smp.Unet("resnet34",encoder_weights=None,in_channels=INCH,classes=1).to(dev)
model.load_state_dict(torch.load(f"{OUT}/best.pt",map_location=dev)); model.eval()
val=set(map(str,json.load(open(f"{OUT}/val_tiles.json"))))
rows=[r for r in csv.DictReader(open(f"{DATA}/manifest.csv")) if r["tile_id"] in val]

# pick patches whose tree fraction is in [0.25,0.6] -> most informative
cand=[]
for r in rows:
    m=np.load(f"{DATA}/mask/{r['name']}.npy"); frac=m.mean()
    if 0.25<=frac<=0.6: cand.append((abs(frac-0.4),r["name"]))
cand.sort(); names=[n for _,n in cand[:6]]

fig,ax=plt.subplots(len(names),3,figsize=(9,3*len(names)))
for i,n in enumerate(names):
    img=np.load(f"{DATA}/img/{n}.npy").transpose(1,2,0)
    m=np.load(f"{DATA}/mask/{n}.npy")
    xn=((img.astype(np.float32)/255.0-MEAN)/STD).astype(np.float32)
    x=torch.from_numpy(xn.transpose(2,0,1).copy()).unsqueeze(0)
    with torch.no_grad(): p=torch.sigmoid(model(x.to(dev)))[0,0].cpu().numpy()
    b=(p>thr).astype(np.uint8)
    ov=np.zeros((*m.shape,3),np.float32)
    ov[(b==1)&(m==1)]=[0,1,0]      # TP green
    ov[(b==1)&(m==0)]=[1,0,0]      # FP red
    ov[(b==0)&(m==1)]=[1,1,0]      # FN yellow
    ax[i,0].imshow(img); ax[i,0].set_title(f"{n}")
    ax[i,1].imshow(m,cmap="Greens",vmin=0,vmax=1); ax[i,1].set_title("ground truth")
    ax[i,2].imshow(img); ax[i,2].imshow(ov,alpha=0.5); ax[i,2].set_title("pred overlay")
    for j in range(3): ax[i,j].axis("off")
fig.legend(handles=[Patch(color='green',label='TP correct'),Patch(color='red',label='FP false+'),
                    Patch(color='yellow',label='FN missed')],loc='lower center',ncol=3)
plt.tight_layout(rect=[0,0.03,1,1]); plt.savefig(f"{OUT}/predictions.png",dpi=90)
print("saved",f"{OUT}/predictions.png","| patches:",names)
