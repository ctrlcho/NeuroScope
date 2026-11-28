"""그림 2: 파이프라인 단계별 시각화."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from _prep import setup, prep, ROOT
from wmh.segment import hysteresis_grow, cleanup
from wmh import viz

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style()
cfg, pri, nm = setup()
SID = "OAS1_0031_MR1"; Z = 100
from wmh.io_oasis import load_subject
s = load_subject(ROOT, SID)
_, terr, dev, dvent, raw, anc = prep(SID, cfg, pri, nm)
seedm = terr & (dev >= cfg.seed_t)
mask = cleanup(hysteresis_grow(dev, terr, cfg.seed_t, cfg.grow_t), s.voxel_mm, cfg.min_lesion_mm3)

titles = ["① 입력 T1 (정규공간, 두개골 제거)",
          "② 심부 백질 영역 (territory)",
          "③ 정상 기준 대비 편차 점수",
          "④ 씨앗(진한) + 성장영역(연한)",
          "⑤ 최종 병변"]
fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.9))
for ax in axes:
    viz.brain(ax, s.t1[:, :, Z])

viz.overlay(axes[1], terr[:, :, Z], viz.TERRITORY, 0.42)
d = np.rot90(np.where(terr[:, :, Z], dev[:, :, Z], np.nan))
im = axes[2].imshow(d, cmap="magma", vmin=0, vmax=8, interpolation="nearest")
viz.overlay(axes[3], (terr & (dev >= cfg.grow_t))[:, :, Z], viz.SERIES[3], 0.45)
viz.overlay(axes[3], seedm[:, :, Z], viz.SERIES[1], 0.85)
viz.overlay(axes[4], mask[:, :, Z], viz.LESION, 0.72)
for ax, t in zip(axes, titles):
    ax.set_title(t, fontsize=9.5)
cb = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.02)
cb.set_label("젊은 대조군 대비 σ", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.suptitle(f"{SID}: 임계값 (씨앗 {cfg.seed_t}σ, 성장 {cfg.grow_t}σ)",
             fontsize=11, y=1.03)
plt.tight_layout()
out = f"{W}/out/figs/fig2_pipeline.png"; plt.savefig(out, bbox_inches="tight"); print(out)
