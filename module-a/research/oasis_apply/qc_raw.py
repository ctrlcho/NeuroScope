"""원본 경로 결과 육안 점검: 고른 중심의 44×60×44 상자 예측을 관상면, 시상면에 겹쳐 그림"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, torch
import matplotlib.font_manager as fm
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
import apply_oasis as A
from loc_cache import combine, LABEL
from seg_auto import seg_side, box_slices, cut, unflip, BOX2
from raw_orient import load_raw_ras
which, out = sys.argv[1], sys.argv[2]; ids = sys.argv[3].split(",") if len(sys.argv) > 3 else None
loc = pd.read_csv(f"raw_loc_{which}.csv"); res = pd.read_csv(f"raw_auto_{which}.csv"); cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv").set_index("ID")
ids = ids or list(res.ID); models = A.load_models()
fig, ax = plt.subplots(len(ids), 4, figsize=(12, 3.1 * len(ids)))
for i, sid in enumerate(ids):
    I = load_raw_ras(sid, False); cmb = combine([tuple(x) for x in loc[loc.ID == sid][["atlas", "side", "x", "y", "z"]].values])
    for j, side in enumerate(["L", "R"]):
        o, cc = seg_side(I, cmb[side], side, models); flip = side == "R"
        lo, sl = box_slices(I.shape, cc, BOX2); p, _ = A.predict(models, cut(I, sl, flip)); pr = unflip(p > 0, flip)
        M = np.zeros(I.shape, bool); M[sl] = pr; c = np.round(np.argwhere(M).mean(0)).astype(int) if M.any() else np.round(cc).astype(int)
        x0, x1, y0, y1, z0, z1 = c[0] - 45, c[0] + 45, c[1] - 45, c[1] + 45, c[2] - 40, c[2] + 40
        cor = I[max(x0, 0):x1, c[1], max(z0, 0):z1]; mc = M[max(x0, 0):x1, c[1], max(z0, 0):z1]
        sag = I[c[0], max(y0, 0):y1, max(z0, 0):z1]; ms = M[c[0], max(y0, 0):y1, max(z0, 0):z1]
        for k, (img, msk, t) in enumerate([(cor, mc, "관상면"), (sag, ms, "시상면")]):
            a = ax[i, 2 * j + k]; a.imshow(img.T, origin="lower", cmap="gray"); a.contour(msk.T, [0.5], colors="r", linewidths=0.8); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{sid[5:9]} {side} {t} | {int(pr.sum())}mm³ CDR {cl.loc[sid,'CDR']}", fontsize=8)
plt.tight_layout(); plt.savefig(out, dpi=80)
