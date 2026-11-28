import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
o1 = pd.read_excel(RESEARCH + '/data/OASIS/OASIS-1/oasis_cross-sectional-5708aa0a98d82080.xlsx')
rel = pd.read_excel(RESEARCH + '/data/OASIS/OASIS-1/oasis_cross-sectional-reliability-063c8642b909ee76.xlsx')
o2 = pd.read_excel(RESEARCH + '/data/OASIS/OASIS-2/oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx')
o1["subj"] = o1.ID.str[:9]; o1["sess"] = o1.ID.str[-3:]
print("OASIS-1 rows", len(o1), "subjects", o1.subj.nunique(), "sessions", o1.sess.value_counts().to_dict())
mr1 = o1[o1.sess=="MR1"].copy()
print("CDR (MR1):", mr1.CDR.value_counts(dropna=False).sort_index().to_dict())
print("CDR missing by age: <60:", mr1[mr1.Age<60].CDR.isna().mean().round(2), " >=60:", mr1[mr1.Age>=60].CDR.isna().mean().round(2))
old = mr1[mr1.Age>=60]
print("Age>=60 CDR:", old.CDR.value_counts(dropna=False).sort_index().to_dict(), "n", len(old))
for c,g in old.groupby("CDR"):
    print(f"  CDR {c}: n={len(g)} age {g.Age.mean():.1f}±{g.Age.std():.1f}  F={ (g['M/F']=='F').mean():.2f}  MMSE {g.MMSE.mean():.1f}  eTIV {g.eTIV.mean():.0f}  nWBV {g.nWBV.mean():.3f}")
cn = (old.CDR==0).sum(); ad = (old.CDR>=1).sum(); vm = (old.CDR==0.5).sum()
print(f"CN(>=60)={cn}, CDR0.5={vm}, CDR>=1={ad}; all-CN accuracy CN vs AD = {cn/(cn+ad):.3f}; CN vs CDR>=0.5 = {cn/(cn+ad+vm):.3f}")
print("MR2 (reliability) ids:", o1[o1.sess=="MR2"].ID.tolist()[:5], "... n", (o1.sess=="MR2").sum(), "| CDR of those subj:", mr1[mr1.subj.isin(o1[o1.sess=='MR2'].subj)].CDR.value_counts(dropna=False).to_dict(), "age range", mr1[mr1.subj.isin(o1[o1.sess=='MR2'].subj)].Age.agg(['min','max']).tolist())
# eTIV vs ASF relation
k = (mr1.eTIV*mr1.ASF); print("eTIV*ASF: mean", k.mean().round(1), "sd", k.std().round(2))
# reliability eTIV agreement
m = rel.assign(subj=rel.ID.str[:9]).merge(mr1[["subj","eTIV","nWBV"]], on="subj", suffixes=("_mr2","_mr1"))
print("reliability eTIV abs % diff: median", (abs(m.eTIV_mr2-m.eTIV_mr1)/m.eTIV_mr1*100).median().round(2), "max", (abs(m.eTIV_mr2-m.eTIV_mr1)/m.eTIV_mr1*100).max().round(2), "| nWBV abs diff median", abs(m.nWBV_mr2-m.nWBV_mr1).median().round(4))
print()
print("OASIS-2 rows", len(o2), "subjects", o2["Subject ID"].nunique())
b = o2[o2.Visit==1]
print("baseline Group:", b.Group.value_counts().to_dict())
print("visits per subject:", o2.groupby("Subject ID").size().value_counts().sort_index().to_dict())
print("baseline CDR:", b.CDR.value_counts().sort_index().to_dict(), "| age", b.Age.min(), b.Age.max())
print("follow-up span (days) max per subj: median", o2.groupby("Subject ID")["MR Delay"].max().median(), "max", o2.groupby("Subject ID")["MR Delay"].max().max())
conv = o2[o2.Group=="Converted"]; print("Converted subjects", conv["Subject ID"].nunique(), "CDR by visit sample:", conv.groupby("Subject ID").CDR.apply(list).head(5).to_dict())
print("demented baseline CDR>=1:", (b[b.Group=="Demented"].CDR>=1).sum(), " CDR0.5:", (b[b.Group=="Demented"].CDR==0.5).sum())
print("eTIV*ASF OASIS-2:", (o2.eTIV*o2.ASF).mean().round(1))
mr1.to_csv("oasis1_mr1.csv", index=False); o2.to_csv("oasis2_long.csv", index=False)
