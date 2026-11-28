import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, json
from scipy import stats
u = pd.read_csv("results/unet_grouped.csv"); b = pd.read_csv(RESEARCH + "/baseline/mas_grouped_k15_c40_s0.csv")
folds = json.load(open(RESEARCH + "/baseline/folds_pairgrouped_seed0.json"))
print("U-Net rows", len(u), "unique ids", u.id.nunique(), "| fold match with baseline split:", (u.fold == u.id.astype(str).map(folds)).all())
print("best epoch per fold:", u.groupby("fold").best_ep.first().to_dict(), "| internal val Dice:", u.groupby("fold").val_dice.first().round(4).to_dict())
m = u.merge(b, on="id", suffixes=("_u", "_b"))
for s in ["u", "b"]:
    m[f"dm_{s}"] = (m[f"d_ant_{s}"] + m[f"d_post_{s}"]) / 2; m[f"verr_{s}"] = (m[f"vol_pred_{s}"] - m[f"vol_gt_{s}"]) / m[f"vol_gt_{s}"] * 100
assert (m.vol_gt_u == m.vol_gt_b).all(), "GT volume mismatch"
m["pair"] = (m.id + 1) // 2
rng = np.random.default_rng(0); pairs = m.pair.unique()
def boot(col):
    g = m.groupby("pair")[col].agg(["sum", "count"]); v = []
    for _ in range(5000):
        s = rng.choice(pairs, len(pairs)); gg = g.loc[s]; v.append(gg["sum"].sum() / gg["count"].sum())
    return np.percentile(v, [2.5, 97.5])
rows = []
for name, s in [("아틀라스 베이스라인", "b"), ("3D U-Net", "u")]:
    ci = boot(f"dm_{s}")
    rows.append({"방법": name, "Dice 앞": m[f"d_ant_{s}"].mean(), "Dice 뒤": m[f"d_post_{s}"].mean(), "Dice 평균": m[f"dm_{s}"].mean(),
                 "95% CI": f"{ci[0]:.3f}~{ci[1]:.3f}", "Dice 전체": m[f"d_whole_{s}"].mean(), "Dice<0.75": int((m[f'dm_{s}'] < 0.75).sum()),
                 "부피 r": np.corrcoef(m.vol_gt_u, m[f"vol_pred_{s}"])[0, 1], "부피 평균오차%": m[f"verr_{s}"].mean(),
                 "절대오차 중앙%": m[f"verr_{s}"].abs().median(), "절대오차 90%": m[f"verr_{s}"].abs().quantile(.9), "최악%": m[f"verr_{s}"].abs().max()})
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.round(3).to_string(index=False))
d = m.dm_u - m.dm_b
print(f"\n쌍별 차이 U-Net-베이스라인: 평균 {d.mean():+.4f}, U-Net이 나은 비율 {(d>0).mean():.3f}, Wilcoxon p = {stats.wilcoxon(m.dm_u, m.dm_b).pvalue:.1e}")
print("fold별 Dice 평균 U-Net:", m.groupby("fold_u" if "fold_u" in m else "fold").dm_u.mean().round(4).to_dict())
# 부피 일치 ICC(2,1)-유사: 절대일치
def icc_a1(x, y):
    X = np.column_stack([x, y]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
print("부피 ICC(2,1) 절대일치: 베이스라인 %.3f / U-Net %.3f" % (icc_a1(m.vol_gt_u, m.vol_pred_b), icc_a1(m.vol_gt_u, m.vol_pred_u)))
print("U-Net 최저 5개:"); print(m.nsmallest(5, "dm_u")[["id", "dm_u", "dm_b", "vol_gt_u", "vol_pred_u", "vol_pred_b"]].round(3).to_string(index=False))
m.to_csv("compare_unet_vs_mas.csv", index=False)
