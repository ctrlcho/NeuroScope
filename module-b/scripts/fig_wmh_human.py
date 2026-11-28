#!/usr/bin/env python3
"""병변이 작을수록 Dice 가 낮아지는 것은 사람도 마찬가지임을 보이는 그림."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import viz                                   # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OURS = viz.SERIES[0]      # 파랑
HUMAN = "#6f6d66"         # 기준선이므로 색이 아니라 회색 ink 로 (계열 색을 쓰지 않는다)


def main():
    viz.apply_style()
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(os.path.join(HERE, "out", "wmh_results.csv"))))
    V = np.array([float(r["gt_ml"]) for r in rows])
    H = np.array([float(r["human_dice"]) for r in rows])
    O = np.array([float(r["dice"]) for r in rows])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # ---- (A) 병변 크기 대 Dice ----
    ax.plot(V, H, "o", ms=5.0, color=HUMAN, mec=viz.SURFACE, mew=1.0, alpha=0.45,
            ls="none", zorder=2)
    ax.plot(V, O, "o", ms=5.0, color=OURS, mec=viz.SURFACE, mew=1.0, alpha=0.6,
            ls="none", zorder=3)
    bands = [(0, 5), (5, 15), (15, 30), (30, 1e9)]
    cx = []
    for lo, hi in bands:
        m = (V >= lo) & (V < hi)
        cx.append(np.median(V[m]))
    for vals, col, name, zo in ((H, HUMAN, "사람 관찰자 두 명끼리", 4), (O, OURS, "우리 파이프라인", 5)):
        my = [np.nanmean(vals[(V >= lo) & (V < hi)]) for lo, hi in bands]
        ax.plot(cx, my, "-o", lw=2.2, ms=8, color=col, mec=viz.SURFACE, mew=1.6,
                zorder=zo, solid_capstyle="round")
        ax.text(cx[-1] * 1.12, my[-1], name, va="center", ha="left", fontsize=9.5,
                color=col, fontweight="600")
    ax.set_xscale("log")
    ax.set_xlim(0.55, 260)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 3, 10, 30, 75])
    ax.set_xticklabels(["1", "3", "10", "30", "75"])
    ax.set_xlabel("전문가 정답 병변 부피 (mL, 로그 눈금)")
    ax.set_ylabel("Dice")
    ax.set_title("A. 병변이 작으면 사람도 Dice 가 낮다", loc="left")

    # ---- (B) 우리 Dice 대 사람 Dice ----
    ax2.plot([0, 1], [0, 1], "-", lw=1.4, color=viz.AXIS, zorder=1)
    ax2.text(0.52, 0.535, "사람과 동점", ha="center", va="bottom", fontsize=9,
             color=viz.MUTED, rotation=39, rotation_mode="anchor")
    sc = ax2.scatter(H, O, s=np.clip(V, 2, 80) * 2.4 + 12, c=OURS, alpha=0.55,
                     edgecolors=viz.SURFACE, linewidths=1.0, zorder=3)
    from scipy import stats as st
    r = st.spearmanr(H, O)[0]
    ax2.set_xlim(0.2, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("사람 관찰자 두 명끼리의 Dice")
    ax2.set_ylabel("우리 파이프라인의 Dice")
    ax2.set_title(f"B. 사람이 어려워한 사람을 우리도 어려워한다: ρ = {r:.3f}", loc="left")
    ax2.text(0.035, 0.955, "원 크기 = 병변 부피\n대각선 아래 = 사람보다 낮음",
             transform=ax2.transAxes, va="top", ha="left", fontsize=9,
             color=viz.INK2, linespacing=1.5)

    fig.tight_layout()
    dest = os.path.join(HERE, "out", "figs", "wmh_human.png")
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    main()
