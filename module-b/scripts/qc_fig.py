"""QC 그림: 피험자 한 명 이상의 병변 오버레이와 점수 분포를 한 장에 본다.

사용법:  python3 scripts/qc_fig.py OAS1_0030_MR1 OAS1_0010_MR1
결과:    out/figs/_qc.png
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from _load_cache import load
from wmh.io_oasis import load_subject
from wmh.paths import data_root
from wmh.config import Config
from wmh.segment import hysteresis_grow, cleanup
from wmh import viz

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style()
root = data_root()
cfg = Config.for_modality("t1")
sids = sys.argv[1:] or ["OAS1_0031_MR1"]
ZS = [84, 100, 112]

fig, axes = plt.subplots(len(sids), len(ZS) + 1,
                         figsize=(3.3 * (len(ZS) + 1), 3.5 * len(sids)))
axes = np.atleast_2d(axes)
for i, sid in enumerate(sids):
    terr, dev, dvent, vox, meta = load(sid)
    mask = cleanup(hysteresis_grow(dev, terr, cfg.seed_t, cfg.grow_t), vox, cfg.min_lesion_mm3)
    s = load_subject(root, sid)
    load_pct = 100.0 * mask.sum() / terr.sum()
    for j, z in enumerate(ZS):
        ax = axes[i, j]
        viz.brain(ax, s.t1[:, :, z])
        viz.overlay(ax, terr[:, :, z], viz.TERRITORY, 0.20)
        viz.overlay(ax, mask[:, :, z], viz.LESION, 0.62)
        cdr = "젊은 대조군" if np.isnan(meta["cdr"]) else f"CDR {meta['cdr']:g}"
        ax.set_title(f"{sid[5:9]}, {meta['age']:.0f}세, {cdr}     z={z}" if j == 0
                     else f"z={z}", fontsize=9)
    ax = axes[i, -1]
    ax.hist(dev[terr], bins=120, range=(-2, 12), color="#7d8ca3")
    for t, c, l in [(cfg.grow_t, viz.SERIES[3], f"성장 {cfg.grow_t}σ"),
                    (cfg.seed_t, viz.SERIES[1], f"씨앗 {cfg.seed_t}σ")]:
        ax.axvline(t, color=c, ls="--", lw=1.3, label=l)
    ax.set_yscale("log"); ax.legend(fontsize=8)
    ax.set_xlabel("정상 기준 대비 편차 (σ)")
    ax.set_title(f"부하 {load_pct:.2f}%, {mask.sum()/1000:.1f} mL, "
                 f"{int(mask.sum())} 복셀", fontsize=9)
plt.tight_layout()
out = f"{W}/out/figs/_qc.png"
plt.savefig(out, bbox_inches="tight")
print(out)
