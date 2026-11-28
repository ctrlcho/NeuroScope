import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for p in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"): fm.fontManager.addfont(p)
names = sorted({f.name for f in fm.fontManager.ttflist if "CJK" in f.name}); print(names[:6])
plt.rcParams.update({"font.family": [n for n in names if n.endswith("KR")][0] if any(n.endswith("KR") for n in names) else names[0], "axes.unicode_minus": False})
SURF, TXT, TXT2, GRID, S1 = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"

mas = pd.read_csv(RESEARCH + "/baseline/mas_grouped_k15_c40_s0.csv")
fs = pd.read_csv(RESEARCH + "/fs/fs_aseg_volumes.csv"); cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv")
d = cl.merge(fs, on="ID"); d = d[(d.Age >= 60) & d.CDR.notna()].copy(); d["hip_etiv"] = d.hip / d.eTIV
d["grp"] = np.where(d.CDR == 0, 0, np.where(d.CDR == 0.5, 1, 2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURF)
for a in ax:
    a.set_facecolor(SURF); a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    for s in ["left", "bottom"]: a.spines[s].set_color(GRID)
    a.tick_params(colors=TXT2, labelsize=9)

# (a) MSD: 정답 부피 vs 아틀라스 베이스라인 부피
a = ax[0]; lo, hi = 1800, 5600
a.plot([lo, hi], [lo, hi], color=TXT2, lw=1, ls="--", zorder=1)
a.scatter(mas.vol_gt, mas.vol_pred, s=22, color=S1, edgecolor=SURF, linewidth=0.8, alpha=0.85, zorder=2)
a.set_xlim(lo, hi); a.set_ylim(lo, hi)
r = np.corrcoef(mas.vol_gt, mas.vol_pred)[0, 1]; med = np.median(np.abs(mas.vol_pred - mas.vol_gt) / mas.vol_gt * 100)
a.set_xlabel("정답 마스크 부피 (mm³)", color=TXT2, fontsize=10); a.set_ylabel("아틀라스 베이스라인 부피 (mm³)", color=TXT2, fontsize=10)
a.set_title("MSD: Dice 0.81인데 부피는 흔들린다", loc="left", color=TXT, fontsize=12, fontweight="bold")
a.text(0.97, 0.04, f"r = {r:.2f}\n절대 오차 중앙값 {med:.1f}%\n(점선 = 완벽 일치)", transform=a.transAxes, va="bottom", ha="right", color=TXT2, fontsize=9)

# (b) OASIS-1 FreeSurfer: 해마/eTIV by CDR
a = ax[1]; rng = np.random.default_rng(0); names = ["CDR 0\n(정상)", "CDR 0.5", "CDR ≥1"]
cn_med = d[d.grp == 0].hip_etiv.mean()
for g in range(3):
    v = d[d.grp == g].hip_etiv.values; x = g + rng.uniform(-0.18, 0.18, len(v))
    a.scatter(x, v, s=16, color=S1, alpha=0.55, edgecolor=SURF, linewidth=0.6, zorder=2)
    m = v.mean(); a.plot([g - 0.28, g + 0.28], [m, m], color=TXT, lw=2, zorder=3)
    lab = f"n={len(v)}" if g == 0 else f"n={len(v)}\n평균 {(m / cn_med - 1) * 100:+.0f}%"
    a.text(g + 0.32, m, lab, va="center", color=TXT2, fontsize=9)
a.set_xticks(range(3)); a.set_xticklabels(names, color=TXT2, fontsize=9); a.set_xlim(-0.5, 2.85)
a.set_ylabel("해마 부피 / eTIV (‰)", color=TXT2, fontsize=10)
a.set_title("OASIS-1 (FreeSurfer): 병의 효과는 -14% ~ -20%", loc="left", color=TXT, fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "왼쪽: MSD 학습 260개, 쌍 단위 5-fold 교차검증, 오른쪽: OASIS-1 60세 이상, FreeSurfer 결과가 있는 189명. 굵은 선 = 평균",
         color=TXT2, fontsize=8)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("fig_volume_vs_effect.png", dpi=150, facecolor=SURF)
print("ok")
