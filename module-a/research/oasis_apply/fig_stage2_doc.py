import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"); plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["font.size"] = 12
from sklearn.metrics import roc_auc_score
d = pd.read_csv("oasis_merged_auto.csv"); v0 = pd.read_csv("oasis_unet_auto_v0_first20.csv")
r = pd.read_csv("raw_auto_disc1.csv").merge(d[["ID", "fix_vol_L", "fix_vol_R"]], on="ID", suffixes=("_raw", "_mgz"))
f = pd.read_csv("oasis_full198_auto.csv")
fig, axs = plt.subplots(2, 2, figsize=(13, 10)); ax = axs.ravel()
e = np.r_[d.err_loc_L, d.err_loc_R]; p = np.r_[d.err_pick_L, d.err_pick_R]
ax[0].hist([e, p], bins=np.arange(0, 21, 1), label=[f"아틀라스 5명 추정 (중앙값 {np.median(e):.1f})", f"U-Net으로 고른 중심 (중앙값 {np.median(p):.1f})"])
ax[0].axvline(7, ls="--", c="gray"); ax[0].text(7.3, ax[0].get_ylim()[1] * 0.6, "상자 여유\n약 ±7mm", fontsize=8, color="gray")
ax[0].set_xlabel("해마 중심까지 거리 (mm), 378개 반구"); ax[0].set_title("① FreeSurfer 없이 위치 찾기"); ax[0].legend(fontsize=8)
grp = ["CN", "CDR0.5", "CDR>=1"]; W = 0.27
for k, (c, name) in enumerate([("fix_dice", "자동 위치"), ("fbd", "FS 중심 + 같은 상자"), ("dice", "FS 외접상자(oracle)")]):
    m = [((d[d.grp == g][f"{c}_L"] + d[d.grp == g][f"{c}_R"]) / 2).mean() for g in grp]
    ax[1].bar(np.arange(3) + (k - 1) * W, m, W, label=name)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["CN (96)", "CDR 0.5 (68)", "CDR≥1 (25)"]); ax[1].set_ylim(0.65, 0.85); ax[1].set_ylabel("Dice (FreeSurfer 기준)")
ax[1].set_title("② 분할 일치도: 자동 위치 = FS 중심 상자"); ax[1].legend(fontsize=8)
a, b = r.fix_vol_L_raw + r.fix_vol_R_raw, r.fix_vol_L_mgz + r.fix_vol_R_mgz
ax[2].scatter(b, a, s=18); lim = [3500, 8000]; ax[2].plot(lim, lim, "k--", lw=0.8); ax[2].set_xlim(lim); ax[2].set_ylim(lim)
ax[2].set_xlabel("orig.mgz 입력 부피 (mm³)"); ax[2].set_ylabel("원본 SUBJ_111 입력 부피 (mm³)")
ax[2].set_title(f"③ 입력 영상 바꿔도 같은 값 (19명, r={np.corrcoef(a,b)[0,1]:.3f})")
rng = np.random.default_rng(0); labs, vals, los, his = [], [], [], []
for name, s, col in [("자동\n198명", f, "A_e"), ("자동\n189명", f[f.src == "mgz"], "A_e"), ("FreeSurfer\n189명", f[f.src == "mgz"], "F_e")]:
    s = s[s.grp != "CDR0.5"]; y = (s.CDR > 0).astype(int).values; v = s[col].values; bs = []
    for _ in range(2000):
        i = rng.integers(0, len(s), len(s))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], -v[i]))
    labs.append(name); vals.append(roc_auc_score(y, -v)); los.append(np.percentile(bs, 2.5)); his.append(np.percentile(bs, 97.5))
ax[3].bar(range(3), vals, yerr=[np.array(vals) - los, np.array(his) - vals], capsize=4, color=["C0", "C0", "C2"], alpha=0.8)
for i, v in enumerate(vals): ax[3].text(i, 0.52, f"{v:.3f}", ha="center", color="w", fontsize=10)
ax[3].set_xticks(range(3)); ax[3].set_xticklabels(labs); ax[3].set_ylim(0.5, 1); ax[3].set_ylabel("AUC (해마/eTIV 하나만)")
ax[3].set_title("④ CN vs AD(CDR≥1): 198명엔 FS 실패 9명 포함")
plt.tight_layout(); plt.savefig(RESEARCH + "/figs/fig_stage2_auto_2x2.png", dpi=90)
