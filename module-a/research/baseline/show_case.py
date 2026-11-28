import sys, json, numpy as np, pandas as pd, ants, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); import baseline_mas as B
df = pd.read_csv("mas_grouped_k15_c40_s0.csv").set_index("id")
cases = [221, 199, 173]
fig, ax = plt.subplots(len(cases), 3, figsize=(10, 3.3 * len(cases)))
for r, t in enumerate(cases):
    fi, fl = B.get(t); chosen = json.loads(df.loc[t, "chosen"])
    votes = np.zeros((3,) + fi.shape, np.int16)
    for a in chosen:
        mi, ml = B.get(a); reg = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN")
        w = ants.apply_transforms(fixed=fi, moving=ml, transformlist=reg["fwdtransforms"], interpolator="genericLabel").numpy().astype(int)
        for k in range(3): votes[k] += (w == k)
    pred = votes.argmax(0); gt = fl.numpy().astype(int); im = fi.numpy()
    c = int(np.argwhere(gt > 0).mean(0)[0])
    ax[r, 0].imshow(im[c].T, cmap="gray", origin="lower"); ax[r, 0].set_title(f"id {t} image (x={c})")
    for j, (lab, name) in enumerate([(gt, "ground truth"), (pred, "multi-atlas")]):
        ax[r, j + 1].imshow(im[c].T, cmap="gray", origin="lower"); ax[r, j + 1].imshow(np.ma.masked_equal(lab[c].T, 0), cmap="autumn", alpha=.5, origin="lower", vmin=1, vmax=2)
        ax[r, j + 1].set_title(f"{name}  vol={(lab>0).sum()}")
    for a_ in ax[r]: a_.axis("off")
plt.tight_layout(); plt.savefig("worst_cases.png", dpi=70)
