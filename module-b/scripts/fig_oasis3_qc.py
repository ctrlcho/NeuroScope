#!/usr/bin/env python3
"""OASIS-3 QC 그림: 세션마다 세 단면에 WMH 결과(빨강=뇌실주위, 주황=심부)와
T1 에서 옮겨온 백질 경계(파랑 선, 정합 확인용)를 겹쳐 그린다.

정답이 없으므로 이 그림이 1차 검증이다. 볼 것:
  - 파란 선(T1 백질 경계)이 FLAIR 의 백질과 맞는가  -> 정합이 됐나
  - 빨강/주황이 FLAIR 에서 밝은 백질 부위에 있는가  -> 병변을 잡았나
  - 피질, 뇌실 안, 두개골에 색이 없는가             -> 거짓양성이 없나
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wmh import viz                                   # noqa: E402
from wmh import io_oasis3 as io                       # noqa: E402
from wmh.config import Config                         # noqa: E402
import run_oasis3 as R                                    # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def age_lookup():
    p = os.path.join(HERE, "out", "oasis3_sessions_meta.csv")
    if not os.path.exists(p):
        return {}
    import csv
    return {r["session"]: r.get("age", "") for r in csv.DictReader(open(p))}


def main():
    viz.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from scipy import ndimage as ndi
    cfg = Config.for_modality("flair")
    sess = [sf for sf in io.list_sessions() if os.path.exists(io.cache_key(R.CACHE, sf.label))]
    ages = age_lookup()
    pv_c, dp_c = ListedColormap([viz.LESION]), ListedColormap([viz.SERIES[3]])

    fig, axes = plt.subplots(len(sess), 3, figsize=(8.0, 2.75 * len(sess)))
    axes = np.atleast_2d(axes)
    for i, sf in enumerate(sess):
        cfg = Config.for_flair_slices(io.slice_mm(sf.flair_json))
        row, s, r = R.run_one(sf, cfg, save_mask=False)
        zs = np.where(s.brain.any(axis=(0, 1)))[0]
        lo, hi = zs.min(), zs.max()
        # 측뇌실 체부 근처(뇌 높이의 45-75%)에서 세 장
        ks = [int(round(lo + f * (hi - lo))) for f in (0.45, 0.6, 0.75)]
        vmax = np.percentile(s.flair[s.brain], 99.5)
        wm = s.seg == io.WM
        st2 = np.zeros((3, 3, 3), bool); st2[:, :, 1] = ndi.generate_binary_structure(2, 1)
        edge = wm ^ ndi.binary_erosion(wm, structure=st2)
        pv = r.mask & (r.dist_vent <= cfg.periventricular_mm)
        dp = r.mask & (r.dist_vent > cfg.periventricular_mm)
        for j, k in enumerate(ks):
            ax = axes[i, j]
            viz.brain(ax, s.flair[:, :, k], vmin=0, vmax=vmax)
            e = np.rot90(edge[:, :, k]).astype(float)
            ax.imshow(np.ma.masked_where(e == 0, e), cmap=ListedColormap([viz.TERRITORY]),
                      alpha=0.35, interpolation="nearest")
            for m, cm in ((pv, pv_c), (dp, dp_c)):
                sl = np.rot90(m[:, :, k]).astype(float)
                ax.imshow(np.ma.masked_where(sl == 0, sl), cmap=cm, alpha=0.8,
                          interpolation="nearest")
            ax.set_title(f"z={k}", fontsize=8, color=viz.MUTED)
        age = ages.get(s.sid, "")
        axes[i, 0].set_ylabel(f"{s.sid}\n{s.scanner}" + (f", {age}세" if age else ""),
                              fontsize=8.5, color=viz.INK2)
        axes[i, 0].yaxis.set_visible(True)
        axes[i, 0].set_yticks([])
        axes[i, 2].text(1.03, 0.5, f"WMH {row['wmh_ml']:.1f} mL\n뇌실주위 {row['pv_ml']:.1f}\n"
                        f"심부 {row['deep_ml']:.1f}\n{row['wmh_count']}개",
                        transform=axes[i, 2].transAxes, va="center", ha="left",
                        fontsize=8.5, color=viz.INK2, linespacing=1.5)
    fig.suptitle("OASIS-3 시범 5세션: 빨강=뇌실주위 WMH, 주황=심부 WMH, 파랑 선=T1 에서 옮긴 백질 경계(정합 확인)",
                 fontsize=9.5, y=1.0)
    fig.tight_layout()
    dest = os.path.join(HERE, "out", "figs", "oasis3_qc.png")
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    main()
