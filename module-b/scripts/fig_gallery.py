"""그림 6: 대표 피험자 병변 오버레이 갤러리."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from _load_cache import load
from wmh.io_oasis import load_subject
from wmh.segment import hysteresis_grow, cleanup
from wmh.config import Config
from wmh import viz

from wmh.paths import data_root
ROOT = data_root()
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style(); cfg = Config.for_modality("t1")
df = pd.read_csv(f"{W}/out/results.csv").set_index("sid")
SIDS = ["OAS1_0025_MR1", "OAS1_0034_MR1", "OAS1_0013_MR1", "OAS1_0021_MR1", "OAS1_0010_MR1"]
ZS = [84, 100, 112]
fig, axes = plt.subplots(len(ZS), len(SIDS), figsize=(3.0 * len(SIDS), 3.05 * len(ZS)))
for j, sid in enumerate(SIDS):
    terr, dev, dvent, vox, meta = load(sid)
    mask = cleanup(hysteresis_grow(dev, terr, cfg.seed_t, cfg.grow_t), vox, cfg.min_lesion_mm3)
    s = load_subject(ROOT, sid)
    r = df.loc[sid]
    cdr = "젊은 대조군" if pd.isna(r["cdr"]) else f"CDR {r['cdr']:g}"
    for i, z in enumerate(ZS):
        ax = axes[i, j]; viz.brain(ax, s.t1[:, :, z])
        viz.overlay(ax, mask[:, :, z], viz.LESION, 0.62)
        if i == 0:
            ax.set_title(f"{sid[5:9]}, {r['age']:.0f}세, {cdr}\n병변부하 {r['lesion_load_pct']:.2f}%"
                         f"  ({r['lesion_volume_ml']:.1f} mL)", fontsize=9.5)
        if j == 0:
            ax.text(-0.06, 0.5, f"z = {z}", transform=ax.transAxes, rotation=90,
                    va="center", ha="right", fontsize=9, color=viz.MUTED)
plt.tight_layout()
out = f"{W}/out/figs/fig5_gallery.png"; plt.savefig(out, bbox_inches="tight"); print(out)
