"""그림 5: 39명 코호트 결과."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from wmh import viz

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
viz.apply_style()
df = pd.read_csv(f"{W}/out/results.csv")
df["load"] = df["lesion_load_pct"]
df["deep_load"] = 100 * df["deep_volume_ml"] / df["territory_volume_ml"]

def grp(r):
    if pd.isna(r["cdr"]):
        return "젊은 대조군"
    return {0.0: "CDR 0", 0.5: "CDR 0.5"}.get(r["cdr"], "CDR 1+")
df["group"] = df.apply(grp, axis=1)
order = ["젊은 대조군", "CDR 0", "CDR 0.5", "CDR 1+"]
colors = {"젊은 대조군": viz.SERIES[0], "CDR 0": viz.SERIES[2],
          "CDR 0.5": viz.SERIES[3], "CDR 1+": viz.SERIES[1]}
# 산점도는 모든 색 쌍이 동시에 보이므로 색만으로 구분하지 않는다(모양 = 보조 부호화).
markers = {"젊은 대조군": "o", "CDR 0": "s", "CDR 0.5": "^", "CDR 1+": "D"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
for g in order:
    d = df[df["group"] == g]
    ax.scatter(d["age"], d["load"], s=54, color=colors[g], label=g, marker=markers[g],
               edgecolor=viz.SURFACE, linewidth=1.2, zorder=3)
m = ~df["age"].isna()
rho, p = stats.spearmanr(df["age"][m], df["load"][m])
ax.set_xlabel("연령 (세)"); ax.set_ylabel("병변 부하 (백질 영역의 %)")
ax.set_title(f"연령과의 관계: Spearman ρ = {rho:+.3f} (p = {p:.1e}, n={m.sum()})", fontsize=10.5)
ax.legend(loc="upper left", ncol=2)

ax = axes[1]
rho2, p2 = stats.spearmanr(df["nwbv"], df["load"])
for g in order:
    d = df[df["group"] == g]
    ax.scatter(d["nwbv"], d["load"], s=54, color=colors[g], marker=markers[g],
               edgecolor=viz.SURFACE, linewidth=1.2, zorder=3)
ax.set_xlabel("nWBV: 정규화 뇌용적 (작을수록 위축)"); ax.set_ylabel("병변 부하 (%)")
ax.set_title(f"뇌 위축과의 관계: ρ = {rho2:+.3f} (p = {p2:.1e})", fontsize=10.5)

ax = axes[2]
pos = np.arange(len(order))
for i, g in enumerate(order):
    v = df[df["group"] == g]["load"].values
    ax.scatter(np.full(len(v), i) + np.random.default_rng(3).uniform(-0.13, 0.13, len(v)),
               v, s=48, color=colors[g], marker=markers[g], edgecolor=viz.SURFACE,
               linewidth=1.1, zorder=3)
    ax.plot([i - 0.26, i + 0.26], [np.median(v)] * 2, color=viz.INK, lw=2.2, zorder=4)
    ax.text(i, np.median(v), f" {np.median(v):.2f}", va="bottom", ha="left",
            fontsize=8.5, color=viz.INK2)
ax.set_xticks(pos); ax.set_xticklabels([f"{g}\n(n={int((df['group']==g).sum())})" for g in order], fontsize=9)
ax.set_ylabel("병변 부하 (%)")
lab = df[~df["cdr"].isna()]
pv = lab[lab["cdr"] >= 0.5]["load"].values; ng = lab[lab["cdr"] == 0]["load"].values
auc = np.mean([[(x > y) + 0.5 * (x == y) for y in ng] for x in pv])
ax.set_title(f"군별 분포 (가로선 = 중앙값)\nCDR≥0.5 판별 AUC = {auc:.3f}, 유의하지 않음", fontsize=10.5)
plt.tight_layout()
out = f"{W}/out/figs/fig4_cohort.png"; plt.savefig(out, bbox_inches="tight"); print(out)
