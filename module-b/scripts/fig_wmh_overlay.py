#!/usr/bin/env python3
"""WMH 챌린지 대표 피험자 3명: FLAIR / 전문가 정답 / 우리 결과를 같은 단면에서 비교."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wmh import viz                                   # noqa: E402
from wmh import io_wmh as io                          # noqa: E402
from wmh import segment as seg_mod                    # noqa: E402
from wmh.config import Config                         # noqa: E402
import eval_wmh as E                                      # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICK = [("Utrecht", "", "31", "잘 된 경우"),
        ("Singapore", "", "56", "중간"),
        ("Singapore", "", "54", "병변이 아주 작은 경우")]


def main():
    viz.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    root = None
    for c in [os.path.join(os.path.dirname(HERE), "wmh_challenge")]:
        if os.path.isdir(os.path.join(c, "training")):
            root = c
    recs = {(r[0], r[2]): r for r in io.list_subjects(root)}
    cfg = Config.for_modality("flair")
    red = ListedColormap([viz.LESION])

    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.9))
    for i, (site, sc, sid, note) in enumerate(PICK):
        s = E.load(root, recs[(site, sid)], "auto")
        terr, _, dist, score, _ = E.one_cached(s, cfg)
        m = seg_mod.segment(score, terr, cfg, s.voxel_mm) & s.eval_mask
        g = s.gt & s.eval_mask
        k = int(np.argmax(g.sum(axis=(0, 1))))          # 정답 병변이 가장 많은 단면
        fl = s.flair[:, :, k]
        vmax = np.percentile(s.flair[s.brain], 99.5)
        d = 2.0 * (m & g).sum() / max(m.sum() + g.sum(), 1)
        vox = s.voxel_volume_mm3 / 1000.0
        for j, (title, mask) in enumerate((("FLAIR", None), ("전문가 정답", g), ("우리 결과", m))):
            ax = axes[i, j]
            viz.brain(ax, fl, vmin=0, vmax=vmax)
            if mask is not None:
                sl = np.rot90(mask[:, :, k]).astype(float)
                ax.imshow(np.ma.masked_where(sl == 0, sl), cmap=red, alpha=0.75,
                          interpolation="nearest")
            if i == 0:
                ax.set_title(title, fontsize=11)
        axes[i, 0].set_ylabel(f"{site}/{sid}\n{note}", fontsize=9.5, color=viz.INK2)
        axes[i, 0].yaxis.set_visible(True)
        axes[i, 0].set_yticks([])
        axes[i, 2].text(1.02, 0.5,
                        f"Dice {d:.3f}\n정답 {g.sum()*vox:.1f} mL\n우리 {m.sum()*vox:.1f} mL",
                        transform=axes[i, 2].transAxes, va="center", ha="left",
                        fontsize=9, color=viz.INK2, linespacing=1.5)
    fig.tight_layout()
    dest = os.path.join(HERE, "out", "figs", "wmh_overlay.png")
    fig.savefig(dest, dpi=170, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    main()
