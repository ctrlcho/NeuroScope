import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, nibabel as nib, glob, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import apply_oasis as A
for p in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Noto Sans CJK JP"})
d = pd.read_csv("oasis_merged.csv"); d["dm"] = (d.dice_L + d.dice_R) / 2
cn = d[d.grp == "CN"].iloc[(d[d.grp == "CN"].dm - d[d.grp == "CN"].dm.median()).abs().argsort()[:1]]
ad = d[d.grp == "CDR>=1"].iloc[(d[d.grp == "CDR>=1"].dm - d[d.grp == "CDR>=1"].dm.median()).abs().argsort()[:1]]
worst = d.nsmallest(2, "dm")
cases = pd.concat([cn, ad, worst]); models = A.load_models()
fig, ax = plt.subplots(len(cases), 3, figsize=(9, 3.1 * len(cases)), facecolor="#fcfcfb")
for i, (_, r) in enumerate(cases.iterrows()):
    p = f"{A.FS_ROOT}/{r.disc}/{r.ID}/mri"
    I = np.asanyarray(nib.as_closest_canonical(nib.load(f"{p}/orig.mgz")).dataobj); S = np.asanyarray(nib.as_closest_canonical(nib.load(f"{p}/aseg.mgz")).dataobj)
    ci, cs = A.crop_side(I, S, 17, False); pr, _ = A.predict(models, ci)
    y = int(np.argwhere(cs).mean(0)[1])   # 관상면 (y 고정)
    tag = {"CN": "정상", "CDR0.5": "CDR 0.5", "CDR>=1": "CDR ≥1"}[r.grp]
    for j, (lab, name) in enumerate([(None, f"{r.ID[5:9]}, {tag}, {int(r.Age)}세"), (cs, "FreeSurfer"), (pr > 0, f"U-Net (Dice {r.dice_L:.2f})")]):
        a = ax[i, j]; a.imshow(ci[:, y, :].T, cmap="gray", origin="lower")
        if lab is not None: a.imshow(np.ma.masked_equal(lab[:, y, :].T.astype(int), 0), cmap="autumn", alpha=0.5, origin="lower", vmin=0, vmax=1)
        a.set_title(name, fontsize=10); a.axis("off")
plt.suptitle("OASIS 왼쪽 해마, 관상면: 위 2명: 중간값 사례 / 아래 2명: Dice 최저", fontsize=11)
plt.tight_layout(); plt.savefig(RESEARCH + "/figs/oasis_qc.png", dpi=90, facecolor="#fcfcfb"); print(cases[["ID", "grp", "dm"]])
