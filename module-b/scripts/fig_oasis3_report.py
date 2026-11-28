#!/usr/bin/env python3
"""7주차 보고서 그림 두 장.
  out/figs/thick_slice.png  : 챌린지 60명을 6 mm 로 두껍게 만들었을 때 Dice 와 부피
  out/figs/oasis3_age.png   : OASIS-3 첫 분석 - 나이 vs WMH, 나이 vs GM-NAWM 대비 (장비별)
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from wmh import viz                                   # noqa: E402

BLUE, ORANGE, GRAY = viz.SERIES[0], viz.SERIES[1], viz.MUTED


def thick():
    import matplotlib.pyplot as plt
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, "out", "thick_slice", "raw*.json"))):
        for r in json.load(open(p)):
            rows[r["rel"]] = r
    rows = list(rows.values())
    d = {"3 mm\n5.0/3.0": [r["r3"]["5.0/3.0"][0] for r in rows],
         "6 mm\n5.0/3.0": [r["r6"]["5.0/3.0"][0] for r in rows],
         "6 mm\n5.0/2.5": [r["r6"]["5.0/2.5"][0] for r in rows]}
    gt = np.array([r["gt_ml3"] for r in rows])
    v_old = np.array([r["r6"]["5.0/3.0"][1] for r in rows])
    v_new = np.array([r["r6"]["5.0/2.5"][1] for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    rng = np.random.default_rng(0)
    cols = [GRAY, ORANGE, BLUE]
    for i, (k, v) in enumerate(d.items()):
        v = np.array(v)
        ax[0].scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=16, color=cols[i], alpha=0.55,
                      linewidths=0)
        ax[0].plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=viz.INK, lw=2)
        ax[0].text(i + 0.29, v.mean(), f"{v.mean():.3f}", va="center", fontsize=9, color=viz.INK)
    ax[0].set_xticks(range(3), list(d.keys()))
    ax[0].set_xlim(-0.5, 2.8)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("Dice (전문가 정답 대비)")
    ax[0].set_title("① 피험자별 Dice (60명, 굵은 선 = 평균)", fontsize=10)

    lim = [0.3, 150]
    ax[1].plot(lim, lim, ls="--", color=GRAY, lw=1)
    ax[1].scatter(gt, v_old, s=16, color=ORANGE, alpha=0.75, linewidths=0,
                  label=f"6 mm, 5.0/3.0 (중앙값 비율 {np.median(v_old / gt):.2f})")
    ax[1].scatter(gt, v_new, s=16, color=BLUE, alpha=0.75, linewidths=0,
                  label=f"6 mm, 5.0/2.5 (중앙값 비율 {np.median(v_new / gt):.2f})")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(lim)
    ax[1].set_ylim(lim)
    ax[1].set_xlabel("정답 부피, 원본 3 mm (mL)")
    ax[1].set_ylabel("6 mm 에서 측정한 부피 (mL)")
    ax[1].set_title("② 부피: 점선 = 완전 일치", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    dest = os.path.join(HERE, "out", "figs", "thick_slice.png")
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    print("->", dest)


def age():
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "out", "oasis3_merged.csv")))]
    first = {}
    for r in sorted(rows, key=lambda r: int(r["days"])):
        first.setdefault(r["subject"], r)
    rows = list(first.values())
    a = np.array([float(r["age"]) for r in rows])
    w = np.array([float(r["wmh_pct_brain"]) for r in rows])
    c = np.array([float(r["flair_contrast"]) for r in rows])
    sc = np.array([r["scanner"] for r in rows])
    style = [("Biograph_mMR", "Biograph mMR (5 mm)", BLUE), ("TrioTim", "TrioTim (6 mm)", ORANGE),
             ("MAGNETOM_Vida", "Vida", GRAY)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for y, axx, ttl, lab, logy in ((w, ax[0], "① 나이 vs WMH", "WMH (뇌 부피 대비 %, 로그)", True),
                                   (c, ax[1], "② 나이 vs FLAIR 회백질–정상백질 대비", "(GM − NAWM) / NAWM", False)):
        for key, name, col in style:
            k = sc == key
            if k.any():
                axx.scatter(a[k], y[k], s=18, color=col, alpha=0.75, linewidths=0,
                            label=f"{name} n={k.sum()}")
        r, p = stats.spearmanr(a, y)
        r = 0.0 if abs(r) < 0.005 else r
        axx.text(0.98, 0.04 if not logy else 0.96, f"ρ = {r:.2f}, p = {p:.2g}" if p >= 0.001 else f"ρ = {r:+.2f}, p < 0.001",
                 transform=axx.transAxes, ha="right", va="bottom" if not logy else "top", fontsize=9, color=viz.INK,
                 bbox=dict(boxstyle="round,pad=0.3", fc=viz.SURFACE, ec=viz.GRID), zorder=5)
        if logy:
            axx.set_yscale("log")
        axx.set_xlabel("나이 (세)")
        axx.set_ylabel(lab)
        axx.set_title(ttl, fontsize=10)
    ax[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    dest = os.path.join(HERE, "out", "figs", "oasis3_age.png")
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    viz.apply_style()
    thick()
    age()
