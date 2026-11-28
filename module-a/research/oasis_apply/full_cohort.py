"""60세 이상 전체 198명: 189명(orig.mgz 경로) + FreeSurfer 실패 9명(원본 SUBJ_111 경로). 원본↔mgz 경로 일치: disc1 19명 r 0.995, 비율 0.996"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv")
a = pd.read_csv("oasis_merged_auto.csv")[["ID", "A", "F"]].assign(src="mgz")
r = pd.read_csv("raw_auto_failed.csv"); r = r.assign(A=r.fix_vol_L + r.fix_vol_R, src="raw", F=np.nan)[["ID", "A", "F", "src"]]
d = pd.concat([a, r]).merge(cl[["ID", "Age", "M/F", "CDR", "eTIV", "nWBV"]], on="ID")
d = d[(d.Age >= 60) & d.CDR.notna()]; d["A_e"] = d.A / d.eTIV; d["F_e"] = d.F / d.eTIV
d["grp"] = np.where(d.CDR == 0, "CN", np.where(d.CDR == 0.5, "CDR0.5", "CDR>=1"))
print("n =", len(d), d.grp.value_counts().to_dict(), "| 원본 경로", int((d.src == "raw").sum()))
g = d.groupby("grp").A_e.agg(["mean", "std", "size"]).loc[["CN", "CDR0.5", "CDR>=1"]]; print(g.round(3).to_string(), "(단위 ‰ = mm³/cm³)")
print("FreeSurfer 실패 9명 (해마/eTIV ‰, 같은 그룹 auto 평균 대비 z):")
for _, x in d[d.src == "raw"].iterrows():
    gg = d[(d.grp == x.grp) & (d.src == "mgz")].A_e; print(f"  {x.ID} {x.grp:7s} {x.A_e:.2f}‰  z={(x.A_e-gg.mean())/gg.std():+.2f}")
rng = np.random.default_rng(0); rows = []
for t, f in {"CN vs AD(CDR≥1)": lambda s: s[s.grp != "CDR0.5"], "CN vs CDR0.5": lambda s: s[s.grp != "CDR>=1"], "CN vs 전체": lambda s: s}.items():
    out = []
    for name, s, col in [("auto 198명", f(d), "A_e"), ("auto 189명", f(d[d.src == "mgz"]), "A_e"), ("FreeSurfer 189명", f(d[d.src == "mgz"]), "F_e")]:
        y = (s.CDR > 0).astype(int).values; v = s[col].values; b = []
        for _ in range(2000):
            i = rng.integers(0, len(s), len(s))
            if y[i].min() != y[i].max(): b.append(roc_auc_score(y[i], -v[i]))
        out.append(f"{name} {roc_auc_score(y, -v):.3f} ({np.percentile(b,2.5):.3f}~{np.percentile(b,97.5):.3f}, n={int((y==0).sum())}/{int((y==1).sum())})")
        rows.append(dict(task=t, method=name, auc=round(roc_auc_score(y, -v), 3), n_cn=int((y == 0).sum()), n_pat=int((y == 1).sum())))
    print(f"  {t:16s} " + " | ".join(out))
pd.DataFrame(rows).to_csv("oasis_auc_full198.csv", index=False); d.to_csv("oasis_full198_auto.csv", index=False)
