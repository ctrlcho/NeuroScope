"""그림 3, 4: 합성 병변 채점 결과와 도메인 시프트 ablation."""
import sys, os, json, glob, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from _prep import setup, ROOT
from wmh.io_oasis import load_subject
from wmh.preprocess import wm_territory, lesion_score, normative_deviation
from wmh.segment import hysteresis_grow, cleanup
from wmh.synth import insert_lesions
from wmh.metrics import evaluate
from wmh import cache, viz

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style()
cfg, pri, nm = setup()
recs = [json.load(open(f)) for f in sorted(glob.glob(cache.path("synth") + "/*.json"))]
grows = [d["grow_t"] for d in recs[0]["sweep"]]
D = np.array([[d["dice"] for d in r["sweep"]] for r in recs])
P = np.array([[d["precision"] for d in r["sweep"]] for r in recs])
R = np.array([[d["recall"] for d in r["sweep"]] for r in recs])

# --- 예시 한 명 재현 ---
SID = "OAS1_0012_MR1"; Z = 100
s = load_subject(ROOT, SID)
terr0, _, dvent = wm_territory(s.seg, pri, s.voxel_mm, p_wm_min=cfg.p_wm_min,
    p_gm_max=cfg.p_gm_max, wm_closing_mm=cfg.wm_closing_mm,
    erode_ventricle_mm=cfg.erode_ventricle_mm, erode_csf_mm=cfg.erode_csf_mm,
    exclude_cortex_mm=cfg.exclude_cortex_mm)
raw0, anc0 = lesion_score(s.t1, s.seg, terr0, cfg, s.voxel_mm)
img_s, gt, specs = insert_lesions(s.t1, s.seg, terr0, dvent, s.voxel_mm,
    seed=zlib.crc32(SID.encode()) % 10000, gm_peak=anc0["gm_peak"], wm_peak=anc0["wm_peak"])
raw, _ = lesion_score(img_s, s.seg, terr0, cfg, s.voxel_mm)
dev = normative_deviation(raw, nm, cfg.normative_floor, raw0)
terr_e = terr0 & (raw < cfg.max_t) & (nm["cover"] >= cfg.min_cover)
pred = cleanup(hysteresis_grow(dev, terr_e, cfg.seed_t, cfg.grow_t), s.voxel_mm, cfg.min_lesion_mm3)
ev = evaluate(pred, gt & terr_e)
zbest = int(np.argmax([(gt[:, :, z] & terr_e[:, :, z]).sum() for z in range(gt.shape[2])]))

fig = plt.figure(figsize=(13.5, 7.2))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.26, wspace=0.22)
for j, (im_, title) in enumerate([
        (s.t1, "원본 (건강한 젊은 대조군)"),
        (img_s, "합성 병변을 심은 영상"),
        (img_s, "정답 마스크"),
        (img_s, "파이프라인 예측")]):
    ax = fig.add_subplot(gs[0, j]); viz.brain(ax, im_[:, :, zbest]); ax.set_title(title, fontsize=9.5)
    if j == 2:
        viz.overlay(ax, (gt & terr_e)[:, :, zbest], viz.SERIES[2], 0.75)
    if j == 3:
        viz.overlay(ax, (gt & terr_e)[:, :, zbest], viz.SERIES[2], 0.45)
        viz.overlay(ax, pred[:, :, zbest], viz.LESION, 0.55)

ax = fig.add_subplot(gs[1, :2])
for arr, c, lab in [(D, viz.SERIES[0], "Dice"), (P, viz.SERIES[1], "precision"), (R, viz.SERIES[2], "recall")]:
    m, sd = arr.mean(0), arr.std(0)
    ax.plot(grows, m, color=c, marker="o", label=lab)
    ax.fill_between(grows, m - sd, m + sd, color=c, alpha=0.13, lw=0)
j = int(np.argmax(D.mean(0)))
ax.axvline(grows[j], color=viz.MUTED, ls="--", lw=1.2)
ax.annotate(f"작동점 {grows[j]}σ, Dice {D[:, j].mean():.3f}", xy=(grows[j], D[:, j].mean()),
            xytext=(grows[j] + 0.18, 0.12), fontsize=9, color=viz.INK2,
            arrowprops=dict(color=viz.MUTED, arrowstyle="->", lw=1.1,
                            connectionstyle="arc3,rad=-0.2"))
ax.set_xlabel("성장 임계값 (젊은 대조군 대비 σ)"); ax.set_ylabel("점수")
ax.set_ylim(0, 1); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
ax.set_title(f"합성 병변 {len(recs)}명 평균: 임계값에 따른 채점 (음영 = ±1SD)", fontsize=10.5)

ax = fig.add_subplot(gs[1, 2:])
names = [x["name"] for x in recs[0]["shift"]]
a = np.array([[r["shift"][i]["normalized"]["dice"] for r in recs] for i in range(len(names))])
b = np.array([[r["shift"][i]["absolute"]["dice"] for r in recs] for i in range(len(names))])
x = np.arange(len(names)); w_ = 0.38
ax.bar(x - w_ / 2, a.mean(1), w_, yerr=a.std(1), color=viz.SERIES[0],
       label="조직 앵커 정규화 (본 파이프라인)", error_kw=dict(ecolor=viz.MUTED, lw=1))
ax.bar(x + w_ / 2, b.mean(1), w_, yerr=b.std(1), color=viz.SERIES[1],
       label="고정 절대강도 임계 (비교군)", error_kw=dict(ecolor=viz.MUTED, lw=1))
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5, rotation=12, ha="right")
ax.set_ylabel("Dice"); ax.set_ylim(0, 0.72); ax.legend(loc="upper right", fontsize=8.5)
ax.set_title("스캐너 도메인 시프트에 대한 강건성", fontsize=10.5)
for xi, v in zip(x - w_ / 2, a.mean(1)):
    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=viz.INK2)
for xi, v in zip(x + w_ / 2, b.mean(1)):
    ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=viz.INK2)

fig.suptitle(f"예시: {SID}, 합성 병변 {len(specs)}개, 이 사람의 Dice {ev['dice']:.3f}"
             f" (precision {ev['precision']:.2f} / recall {ev['recall']:.2f})", fontsize=10, y=0.99)
out = f"{W}/out/figs/fig3_synth.png"; plt.savefig(out, bbox_inches="tight"); print(out)
