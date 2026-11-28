import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, glob, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for p in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"): fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
SURF, TXT, TXT2, GRID, S1, S2 = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
m = pd.read_csv(RESEARCH + "/unet/compare_unet_vs_mas.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=SURF)
def style(a):
    a.set_facecolor(SURF); a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    for s in ["left", "bottom"]: a.spines[s].set_color(GRID)
    a.tick_params(colors=TXT2, labelsize=9)
lo, hi = 1800, 5600
for k, (s, name, col) in enumerate([("b", "아틀라스 베이스라인", S1), ("u", "3D U-Net", S2)]):
    a = ax[k]; style(a); a.plot([lo, hi], [lo, hi], color=TXT2, lw=1, ls="--", zorder=1)
    a.scatter(m.vol_gt_u, m[f"vol_pred_{s}"], s=20, color=col, edgecolor=SURF, linewidth=0.8, alpha=0.85, zorder=2)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    r = np.corrcoef(m.vol_gt_u, m[f"vol_pred_{s}"])[0, 1]; e = m[f"verr_{s}"].abs().median(); dm = m[f"dm_{s}"].mean()
    a.set_title(f"{name}", loc="left", color=TXT, fontsize=12, fontweight="bold")
    a.text(0.97, 0.04, f"Dice {dm:.3f}\n부피 r = {r:.2f}\n절대 오차 중앙값 {e:.1f}%", transform=a.transAxes, ha="right", va="bottom", color=TXT2, fontsize=9)
    a.set_xlabel("정답 마스크 부피 (mm³)", color=TXT2, fontsize=10)
    if k == 0: a.set_ylabel("예측 부피 (mm³)", color=TXT2, fontsize=10)
# (c) 쌍별 Dice 비교
a = ax[2]; style(a); a.plot([0.45, 0.95], [0.45, 0.95], color=TXT2, lw=1, ls="--", zorder=1)
a.scatter(m.dm_b, m.dm_u, s=20, color=TXT2, alpha=0.6, edgecolor=SURF, linewidth=0.8, zorder=2)
a.set_xlim(0.45, 0.95); a.set_ylim(0.45, 0.95); a.set_aspect("equal")
a.set_xlabel("베이스라인 Dice (앞, 뒤 평균)", color=TXT2, fontsize=10); a.set_ylabel("U-Net Dice (앞, 뒤 평균)", color=TXT2, fontsize=10)
a.set_title("같은 영상끼리 비교", loc="left", color=TXT, fontsize=12, fontweight="bold")
a.text(0.97, 0.04, f"U-Net이 나은 영상 {(m.dm_u > m.dm_b).mean() * 100:.0f}%\n점선 위 = U-Net 우세", transform=a.transAxes, ha="right", va="bottom", color=TXT2, fontsize=9)
fig.text(0.01, 0.01, "MSD Task04 학습 260개, 쌍(같은 사람 좌/우) 단위 5-fold 교차검증, 두 방법 모두 같은 fold 배정. 점선 = 완벽 일치", color=TXT2, fontsize=8)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("fig_unet_vs_mas.png", dpi=150, facecolor=SURF); print("ok")
