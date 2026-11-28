#!/usr/bin/env python3
"""WMH 챌린지 결과 그림: (A) 사람 천장 대비 Dice  (B) 병변 부피 일치도."""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import viz                                   # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "out", "figs")
SITES = ["Utrecht", "Amsterdam", "Singapore"]
COLOR = dict(zip(SITES, viz.SERIES[:3]))


def main():
    viz.apply_style()
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(os.path.join(HERE, "out", "wmh_results.csv"))))
    S = json.load(open(os.path.join(HERE, "out", "wmh_summary.json")))
    ceil_mean = S["inter_observer"]["o3_vs_o4_mean"]
    ceil_med = S["inter_observer"]["o3_vs_o4_median"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    rng = np.random.default_rng(20260928)

    # ---------------- (A) Dice, 사람 천장과 함께 ----------------
    axA.axhspan(min(ceil_mean, ceil_med), max(ceil_mean, ceil_med),
                color=viz.MUTED, alpha=0.12, lw=0, zorder=0)
    axA.axhline(ceil_mean, color=viz.INK2, lw=1.4, ls=(0, (5, 3)), zorder=1)
    axA.text(-0.44, 0.955, f"– – –  사람 관찰자 두 명이 같은 60명을 따로 그렸을 때의 일치도  {ceil_mean:.2f}",
             ha="left", va="center", fontsize=9, color=viz.INK2)

    for i, site in enumerate(SITES):
        d = np.array([float(r["dice"]) for r in rows if r["site"] == site])
        x = i + rng.uniform(-0.17, 0.17, d.size)
        axA.plot(x, d, "o", ms=5.5, color=COLOR[site], mec=viz.SURFACE, mew=1.0,
                 alpha=0.92, ls="none", zorder=3, label=f"{site} (n={d.size})")
        axA.plot([i - 0.3, i + 0.3], [d.mean()] * 2, "-", lw=2.4,
                 color=COLOR[site], zorder=4, solid_capstyle="round")
        axA.text(i + 0.345, d.mean(), f"{d.mean():.3f}", va="center", ha="left",
                 fontsize=9.5, color=viz.INK, fontweight="600")

    all_d = np.array([float(r["dice"]) for r in rows])
    axA.set_xticks(range(len(SITES)))
    # 사이트별 복셀 크기는 직접 측정한 값이다 (제조사는 Amsterdam 폴더명 GE3T 외에는 표기하지 않는다).
    VOX = {"Utrecht": "0.96×0.96×3.0 mm",
           "Amsterdam": "1.20×0.98×3.0 mm (GE3T)",
           "Singapore": "1.00×1.00×3.0 mm"}
    axA.set_xticklabels([f"{s}\n{VOX[s]}" for s in SITES], fontsize=8.5)
    axA.set_ylim(0, 1.0)
    axA.set_ylabel("Dice (전문가 정답 대비)")
    axA.set_title(f"A. 스캐너 3종, 60명: 평균 {all_d.mean():.3f} / 중앙 {np.median(all_d):.3f}",
                  loc="left")
    axA.legend(loc="lower left", ncol=1, handletextpad=0.4, borderaxespad=0.6)
    axA.grid(axis="x", visible=False)

    # ---------------- (B) 부피 일치도 ----------------
    p = np.array([float(r["pred_ml"]) for r in rows])
    g = np.array([float(r["gt_ml"]) for r in rows])
    hi = max(p.max(), g.max()) * 1.08
    axB.plot([0, hi], [0, hi], "-", lw=1.4, color=viz.AXIS, zorder=1)
    axB.text(hi * 0.60, hi * 0.635, "완전 일치선", ha="center", va="bottom",
             fontsize=9, color=viz.MUTED, rotation=41, rotation_mode="anchor")
    for site in SITES:
        m = np.array([r["site"] == site for r in rows])
        axB.plot(g[m], p[m], "o", ms=5.5, color=COLOR[site], mec=viz.SURFACE,
                 mew=1.0, alpha=0.92, ls="none", zorder=3, label=site)
    axB.set_xlim(0, hi)
    axB.set_ylim(0, hi)
    axB.set_xlabel("전문가 정답 병변 부피 (mL)")
    axB.set_ylabel("우리 파이프라인 (mL)")
    axB.set_title(f"B. 병변 부피: Pearson r = {S['volume']['pearson_r']:.3f}", loc="left")
    axB.text(0.035, 0.955,
             f"Spearman ρ = {S['volume']['spearman_rho']:.3f}\n"
             f"중앙 편향 {S['volume']['bias_median_ml']:+.1f} mL\n"
             f"95% 한계 {S['volume']['ba_lower']:+.0f} ~ {S['volume']['ba_upper']:+.0f} mL",
             transform=axB.transAxes, va="top", ha="left", fontsize=9, color=viz.INK2,
             linespacing=1.5)
    axB.legend(loc="lower right", handletextpad=0.4)

    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, "wmh_dice.png")
    fig.tight_layout()
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    main()
