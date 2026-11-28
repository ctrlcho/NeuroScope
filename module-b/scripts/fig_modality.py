"""그림 1: 왜 T1 만으로는 WMH 를 '고신호'로 잡을 수 없는가."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from wmh.io_oasis import load_subject, WM, GM
from wmh import viz

from wmh.paths import data_root
ROOT = data_root()
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style()

pat = load_subject(ROOT, "OAS1_0031_MR1")
ctl = load_subject(ROOT, "OAS1_0002_MR1")
Z = 100

fig = plt.figure(figsize=(11.5, 7.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.22, wspace=0.18)

ax = fig.add_subplot(gs[0, 0]); viz.brain(ax, pat.t1[:, :, Z])
ax.set_title("OAS1_0031", fontsize=10)
for tgt in ((70, 80), (108, 84)):
    ax.annotate("", xy=tgt, xytext=(28, 26),
                arrowprops=dict(color="#eda100", arrowstyle="->", lw=1.4,
                                connectionstyle="arc3,rad=0.15"))
ax.text(2, 18, "뇌실주위 백질 이상: T1 에서는\n밝아지는 게 아니라 어두워진다",
        fontsize=8.5, color="#eda100", va="top")

ax = fig.add_subplot(gs[0, 1]); viz.brain(ax, ctl.t1[:, :, Z])
ax.set_title("OAS1_0002", fontsize=10)

ax = fig.add_subplot(gs[0, 2])
sl = np.rot90(pat.t1[:, :, Z])
ax.imshow(sl[62:118, 58:122], cmap="gray", vmin=0, vmax=1700, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("확대: 뇌실 주변", fontsize=10)

ax = fig.add_subplot(gs[1, :2])
wm = pat.t1[pat.seg == WM]; gm = pat.t1[pat.seg == GM]
ax.hist(gm, bins=140, range=(1, 1900), color=viz.SERIES[0], alpha=0.75, label="회백질 (FAST 라벨)")
ax.hist(wm, bins=140, range=(1, 1900), color=viz.SERIES[1], alpha=0.75, label="백질 (FAST 라벨)")
ax.set_xlabel("T1 신호 강도"); ax.set_ylabel("복셀 수")
ax.set_title("T1 강도 분포에는 '병변만의 밝은 봉우리'가 없다", fontsize=10.5)
ax.legend(loc="upper left")
y1 = ax.get_ylim()[1]
ax.annotate("FLAIR 라면 병변이 이 바깥쪽에\n별도 봉우리로 떠오른다",
            xy=(1880, y1 * 0.05), xytext=(1180, y1 * 0.93),
            fontsize=8.5, color=viz.INK2, ha="left", va="top",
            arrowprops=dict(color=viz.MUTED, arrowstyle="->", lw=1.2,
                            connectionstyle="arc3,rad=-0.25"))
ax.annotate("두 봉우리가 맞닿아 있다.\nT1 에서 병변은 회백질과 같은 밝기",
            xy=(1120, y1 * 0.13), xytext=(60, y1 * 0.62),
            fontsize=8.5, color=viz.INK2,
            arrowprops=dict(color=viz.MUTED, arrowstyle="->", lw=1.2))

ax = fig.add_subplot(gs[1, 2]); ax.axis("off"); ax.grid(False)
ax.text(0, 1.0, "요약", fontsize=11, weight="bold", va="top", color=viz.INK)
ax.text(0, 0.86,
        "• WMH 의 '고신호'는 FLAIR 에서의 밝기다\n"
        "• OAS1 전 39명, 148 스캔이 모두 MPRAGE(T1)\n"
        "• T1 에서 같은 병변은 어둡고 회백질과 겹친다\n"
        "• 전문가 병변 마스크도 없다 → Dice 계산 불가\n\n"
        "→ 목표를 'T1 기반 백질 신호 이상 정량화'로\n"
        "   다시 정의하고, 채점은 합성 병변으로 한다",
        fontsize=9, va="top", color=viz.INK2, linespacing=1.75)

out = f"{W}/out/figs/fig1_modality.png"
plt.savefig(out, bbox_inches="tight"); print(out)
