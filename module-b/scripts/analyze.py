"""임상 변수와의 관계 분석: 정답 마스크가 없을 때의 타당성 검증(construct validity).

정답 병변 마스크가 없으므로 Dice 로는 실제 데이터를 채점할 수 없다. 대신
"이 지표가 알려진 임상 사실과 같은 방향으로 움직이는가"를 본다.
  - 나이가 많을수록 백질 병변이 많다        -> 양의 상관
  - 인지기능(CDR/MMSE)이 나쁠수록 많다      -> 양/음의 상관
  - 뇌 위축(nWBV 낮음)과 동반된다           -> 음의 상관
그리고 "나이를 통제해도 CDR 과 관련이 있는가"까지 확인한다.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from scipy import stats

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(f"{W}/out/results.csv")
df["load"] = df["lesion_load_pct"]
out = {"n_total": int(len(df))}

print("=" * 72)
print("1. 군별 병변부하 (%)")
print("=" * 72)
def grp(r):
    if pd.isna(r["cdr"]):
        return "젊은 대조군"
    return {0.0: "CDR 0 (정상)", 0.5: "CDR 0.5 (매우 경도)"}.get(r["cdr"], "CDR 1+ (경도 이상)")
df["group"] = df.apply(grp, axis=1)
order = ["젊은 대조군", "CDR 0 (정상)", "CDR 0.5 (매우 경도)", "CDR 1+ (경도 이상)"]
g = df.groupby("group")["load"].agg(["count", "median", "mean", "std", "min", "max"]).reindex(order)
print(g.round(2).to_string())
out["groups"] = {k: {kk: (None if pd.isna(vv) else round(float(vv), 3)) for kk, vv in v.items()}
                 for k, v in g.to_dict("index").items()}

print()
print("=" * 72)
print("2. 상관 (Spearman): 전체 39명 / 임상라벨 보유 25명")
print("=" * 72)
def sp(a, b, label):
    m = (~pd.isna(a)) & (~pd.isna(b))
    r, p = stats.spearmanr(a[m], b[m])
    print("  %-34s rho = %+.3f   p = %.4g   (n=%d)" % (label, r, p, m.sum()))
    return {"rho": round(float(r), 4), "p": float(p), "n": int(m.sum())}

out["corr"] = {}
out["corr"]["age_all"] = sp(df["age"], df["load"], "연령 vs 병변부하 (전체 39명)")
lab = df[~df["cdr"].isna()]
out["corr"]["age_lab"] = sp(lab["age"], lab["load"], "연령 vs 병변부하 (임상라벨군 25명)")
out["corr"]["cdr"] = sp(lab["cdr"], lab["load"], "CDR vs 병변부하")
out["corr"]["mmse"] = sp(lab["mmse"], lab["load"], "MMSE vs 병변부하")
out["corr"]["nwbv"] = sp(df["nwbv"], df["load"], "nWBV(뇌용적비) vs 병변부하")

print()
print("=" * 72)
print("3. 연령을 통제한 뒤에도 CDR 과 관련이 있는가 (부분상관)")
print("=" * 72)
def partial(x, y, z):
    m = (~pd.isna(x)) & (~pd.isna(y)) & (~pd.isna(z))
    x, y, z = x[m], y[m], z[m]
    rxy = stats.spearmanr(x, y).statistic
    rxz = stats.spearmanr(x, z).statistic
    ryz = stats.spearmanr(y, z).statistic
    r = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    n = int(m.sum())
    t = r * np.sqrt((n - 3) / max(1e-9, 1 - r ** 2))
    p = 2 * (1 - stats.t.cdf(abs(t), n - 3))
    return r, p, n
r, p, n = partial(lab["cdr"], lab["load"], lab["age"])
print("  CDR vs 병변부하 | 연령 통제   rho = %+.3f  p = %.4g  (n=%d)" % (r, p, n))
out["partial_cdr_given_age"] = {"rho": round(float(r), 4), "p": float(p), "n": n}

print()
print("=" * 72)
print("4. 인지저하(CDR>=0.5) 판별력: 임상라벨 보유 25명만")
print("=" * 72)
pos = lab[lab["cdr"] >= 0.5]["load"].values
neg = lab[lab["cdr"] == 0]["load"].values
auc = np.mean([[(a > b) + 0.5 * (a == b) for b in neg] for a in pos])
u, pu = stats.mannwhitneyu(pos, neg, alternative="greater")
print("  AUC = %.3f   (양성 n=%d, 음성 n=%d)   Mann-Whitney U p = %.4g" % (auc, len(pos), len(neg), pu))
print("  중앙값: CDR>=0.5 %.2f%%  vs  CDR=0 %.2f%%" % (np.median(pos), np.median(neg)))
out["auc_cdr"] = {"auc": round(float(auc), 4), "n_pos": len(pos), "n_neg": len(neg), "p": float(pu)}

# 연령 보정 AUC: 65세 이상만
old = lab[lab["age"] >= 65]
pos2 = old[old["cdr"] >= 0.5]["load"].values
neg2 = old[old["cdr"] == 0]["load"].values
if len(pos2) and len(neg2):
    auc2 = np.mean([[(a > b) + 0.5 * (a == b) for b in neg2] for a in pos2])
    print("  65세 이상만: AUC = %.3f  (양성 n=%d, 음성 n=%d)" % (auc2, len(pos2), len(neg2)))
    out["auc_cdr_over65"] = {"auc": round(float(auc2), 4), "n_pos": len(pos2), "n_neg": len(neg2)}

print()
print("=" * 72)
print("5. 병변 위치 분포")
print("=" * 72)
df["pv_frac"] = df["pv_volume_ml"] / df["lesion_volume_ml"].replace(0, np.nan)
print("  뇌실주위 비율 중앙값: %.1f%%  (병변이 있는 %d명 기준)"
      % (100 * df["pv_frac"].median(), int((df["lesion_volume_ml"] > 0).sum())))
out["pv_fraction_median"] = round(float(df["pv_frac"].median()), 4)


print()
print("=" * 72)
print("6. 이 지표가 '위축'이 아니라 '병변'을 보고 있는가")
print("=" * 72)
# 뇌실주위 병변은 뇌실 확장에 따른 부분용적 효과에 오염되기 쉽다.
# 뇌실에서 10mm 이상 떨어진 심부 병변만 따로 보면 그 오염이 줄어든다.
df["deep_load"] = 100.0 * df["deep_volume_ml"] / df["territory_volume_ml"]
out["corr_deep"] = {}
out["corr_deep"]["age"] = sp(df["age"], df["deep_load"], "연령 vs 심부 병변부하 (39명)")
out["corr_deep"]["nwbv"] = sp(df["nwbv"], df["deep_load"], "nWBV vs 심부 병변부하 (39명)")
lab2 = df[~df["cdr"].isna()]
out["corr_deep"]["cdr"] = sp(lab2["cdr"], lab2["deep_load"], "CDR vs 심부 병변부하 (25명)")
r, p, n = partial(df["age"], df["load"], df["nwbv"])
print("  연령 vs 병변부하 | nWBV 통제   rho = %+.3f  p = %.4g  (n=%d)" % (r, p, n))
out["partial_age_given_nwbv"] = {"rho": round(float(r), 4), "p": float(p), "n": n}
r, p, n = partial(df["nwbv"], df["load"], df["age"])
print("  nWBV vs 병변부하 | 연령 통제   rho = %+.3f  p = %.4g  (n=%d)" % (r, p, n))
out["partial_nwbv_given_age"] = {"rho": round(float(r), 4), "p": float(p), "n": n}

with open(f"{W}/out/analysis.json", "w") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("\n-> out/analysis.json")
