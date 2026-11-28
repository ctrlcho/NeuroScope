import pandas as pd, numpy as np
o1 = pd.read_csv("oasis1_mr1.csv"); o2 = pd.read_csv("oasis2_long.csv")
# strict: same sex, same age at some OASIS-2 visit, eTIV equal after rounding (|diff|<=1), nWBV within 0.01
m = o2.merge(o1, on="M/F", suffixes=("_2","_1"))
strict = m[(m.Age_2==m.Age_1) & (abs(m.eTIV_2-m.eTIV_1)<=1.0) & (abs(m.nWBV_2-m.nWBV_1)<=0.01)]
print("strict visit-level matches:", len(strict), "| OASIS-2 subj:", strict["Subject ID"].nunique(), "| OASIS-1 subj:", strict.ID.nunique())
# null: same criteria but age offset by +/-1 year and eTIV shifted by 3%
for dage, f in [(1,1.0),(0,1.03),(0,0.97)]:
    n = m[(m.Age_2==m.Age_1+dage) & (abs(m.eTIV_2-m.eTIV_1*f)<=1.0) & (abs(m.nWBV_2-m.nWBV_1)<=0.01)]
    print(f"  null (age+{dage}, eTIV x{f}):", len(n))
s = strict[["Subject ID","MRI ID","Visit","Age_2","eTIV_2","eTIV_1","nWBV_2","nWBV_1","CDR_2","CDR_1","ID","Group"]]
print(s.head(12).to_string())
print("which visit matched:", s.Visit.value_counts().to_dict())
print("CDR agreement at matched visit:", (s.CDR_2==s.CDR_1).mean().round(3), pd.crosstab(s.CDR_2, s.CDR_1).to_dict())
print("OASIS-1 >=60 subjects that appear in OASIS-2:", s.ID.nunique(), "of", (o1.Age>=60).sum())
print("by OASIS-1 CDR:", o1[o1.ID.isin(s.ID)].CDR.value_counts().sort_index().to_dict())
s.to_csv("oasis1_oasis2_overlap.csv", index=False)
