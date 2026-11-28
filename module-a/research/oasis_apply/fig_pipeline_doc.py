"""보고서용: 한 사람(OAS1_0001)이 파이프라인을 지나는 단계별 출력"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"); plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["font.size"] = 13
import apply_oasis as A
from loc_cache import load_ras, combine, FS
from seg_auto import seg_side, box_slices, cut, unflip, BOX2
sid, disc = "OAS1_0001_MR1", "disc1"
I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz").astype(np.float32)
loc = pd.read_csv("loc_cache.csv"); g = loc[loc.ID == sid]; cmb = combine([tuple(x) for x in g[["atlas", "side", "x", "y", "z"]].values])
models = A.load_models(); res = {}
for side in ["L", "R"]:
    o, cc = seg_side(I, cmb[side], side, models); flip = side == "R"
    lo, sl = box_slices(I.shape, cc, BOX2); p, _ = A.predict(models, cut(I, sl, flip)); lab = unflip(p, flip)
    res[side] = dict(cc=cc, lo=lo, sl=sl, lab=lab)
fig, axs = plt.subplots(2, 3, figsize=(13, 9.6)); ax = axs.ravel(); kw = dict(origin="lower", cmap="gray")
cL = res["L"]["cc"]; xs = int(round(cL[0]))
ax[0].imshow(I[xs].T, **kw); ax[0].set_title("① 입력 T1 (시상면)\n256×256×256, 1mm")
zc = int(round((cmb["L"][2] + cmb["R"][2]) / 2)); ax[1].imshow(I[:, :, zc].T, **kw)
for side, c in [("L", "#ffd400"), ("R", "#00d0ff")]:
    pts = g[g.side == side]; ax[1].scatter(pts.x, pts.y, s=14, c=c, edgecolors="k", linewidths=0.3)
    ax[1].scatter([cmb[side][0]], [cmb[side][1]], marker="+", s=160, c="r", linewidths=1.8)
ax[1].set_title("② 아틀라스 5명 정합 → 해마 중심 추정\n(점: 아틀라스별, +: 중앙값)")
yc = int(round(cL[1])); ax[2].imshow(I[:, yc, :].T, **kw)
for side, c in [("L", "#ffd400"), ("R", "#00d0ff")]:
    lo = res[side]["lo"]; ax[2].add_patch(Rectangle((lo[0], lo[2]), BOX2[0], BOX2[2], fill=False, ec=c, lw=1.5))
ax[2].set_title("③ 관심영역 자르기\n좌우 각 44×60×44 상자 (관상면)")
sl = res["L"]["sl"]; crop = I[sl]; lo_, hi_ = np.percentile(crop, [1, 99]); cn = np.clip((crop - lo_) / (hi_ - lo_), 0, 1)
lab = res["L"]["lab"]; xi = int(np.argmax((lab > 0).sum((1, 2))))
ax[3].imshow(cn[xi].T, origin="lower", cmap="gray", vmin=0, vmax=1); ax[3].set_title("④ 밝기 정규화 (1~99 백분위 → 0~1)\n왼쪽 상자, 시상면")
ax[4].imshow(cn[xi].T, origin="lower", cmap="gray", vmin=0, vmax=1)
ov = np.ma.masked_where(lab[xi] == 0, lab[xi]); ax[4].imshow(ov.T, origin="lower", cmap=ListedColormap(["#ffd400", "#ff6a00"]), vmin=1, vmax=2, alpha=0.6, interpolation="nearest")
ax[4].set_title("⑤ 3D U-Net 분할 (5개 모델 앙상블)\n노랑: 해마 머리, 주황: 몸통과 꼬리")
M = np.zeros(I.shape, np.int64)
for side in ["L", "R"]: M[res[side]["sl"]] = np.maximum(M[res[side]["sl"]], res[side]["lab"])
yy = int(round(np.argwhere(M > 0)[:, 1].mean())); zz = int(round(np.argwhere(M > 0)[:, 2].mean()))
ax[5].imshow(I[60:196, yy, zz - 45:zz + 55].T, **kw); m2 = np.ma.masked_where(M[60:196, yy, zz - 45:zz + 55] == 0, M[60:196, yy, zz - 45:zz + 55])
ax[5].imshow(m2.T, origin="lower", cmap=ListedColormap(["#ffd400", "#ff6a00"]), vmin=1, vmax=2, alpha=0.6, interpolation="nearest")
vL, vR = int((res["L"]["lab"] > 0).sum()), int((res["R"]["lab"] > 0).sum())
ax[5].set_title(f"⑥ 결과: 좌 {vL:,} / 우 {vR:,} mm³\n(관상면, 영상 왼쪽 = 환자 왼쪽)")
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.suptitle("OAS1_0001: FreeSurfer 없이 원본 T1에서 해마 부피까지", y=1.0, fontsize=15)
plt.tight_layout(); plt.savefig(RESEARCH + "/figs/fig_pipeline_steps_2x3.png", dpi=90, bbox_inches="tight")
print(vL, vR)
