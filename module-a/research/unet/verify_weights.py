import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch, numpy as np, nibabel as nib, pandas as pd, json
from monai.networks.nets import UNet
R = RESEARCH + "/data/Task04_Hippocampus"; PAD = (48, 64, 48)
folds = json.load(open(RESEARCH + "/baseline/folds_pairgrouped_seed0.json")); u = pd.read_csv("results/unet_grouped.csv").set_index("id")
def load(i):
    im = nib.load(f"{R}/imagesTr/hippocampus_{i:03d}.nii.gz").get_fdata().astype(np.float32); lb = nib.load(f"{R}/labelsTr/hippocampus_{i:03d}.nii.gz").get_fdata().astype(int)
    lo, hi = np.percentile(im, [1, 99]); return np.clip((im - lo) / (hi - lo + 1e-8), 0, 1), lb
def dice(a, b, k): a, b = a == k, b == k; return 2 * (a & b).sum() / (a.sum() + b.sum())
rows = []
for f in range(5):
    m = UNet(3, 1, 3, (16, 32, 64, 128), (2, 2, 2), num_res_units=2); m.load_state_dict(torch.load(f"results/unet_fold{f}.pt", map_location="cpu")); m.eval()
    for i in [int(k) for k, v in folds.items() if v == f][:3]:
        im, lb = load(i); x = np.zeros(PAD, np.float32); o = [(P - s) // 2 for P, s in zip(PAD, im.shape)]
        x[o[0]:o[0]+im.shape[0], o[1]:o[1]+im.shape[1], o[2]:o[2]+im.shape[2]] = im
        with torch.no_grad(): p = m(torch.from_numpy(x)[None, None]).argmax(1)[0].numpy()[o[0]:o[0]+im.shape[0], o[1]:o[1]+im.shape[1], o[2]:o[2]+im.shape[2]]
        rows.append((f, i, round((dice(p, lb, 1) + dice(p, lb, 2)) / 2, 4), round((u.loc[i, "d_ant"] + u.loc[i, "d_post"]) / 2, 4)))
r = pd.DataFrame(rows, columns=["fold", "id", "재계산", "CSV"]); print(r.to_string(index=False)); print("최대 차이:", (r.재계산 - r.CSV).abs().max())
