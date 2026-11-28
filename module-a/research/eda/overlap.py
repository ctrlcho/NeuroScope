import pandas as pd, numpy as np
o1 = pd.read_csv("oasis1_mr1.csv"); o2 = pd.read_csv("oasis2_long.csv")
o1 = o1[o1.Age>=55].copy()
def edu_code(y):
    return 1 if y<12 else 2 if y==12 else 3 if y<16 else 4 if y==16 else 5
o2["educ_code"] = o2.EDUC.apply(edu_code)
def match(o1, o2, etiv_tol=0.02, shift=1.0):
    hits = []
    for s, g in o2.groupby("Subject ID"):
        r = g.iloc[0]
        c = o1[(o1["M/F"]==r["M/F"])]
        c = c[(abs(c.eTIV*shift - r.eTIV)/r.eTIV <= etiv_tol)]
        c = c[(c.Educ==r.educ_code)]
        c = c[(c.SES.isna()) | (np.isnan(r.SES)) | (c.SES==r.SES)]
        c = c[(c.Age >= g.Age.min()-6) & (c.Age <= g.Age.max()+6)]
        # nWBV consistent with aging ~ -0.004/yr, tolerance 0.02
        pred = r.nWBV + (c.Age - r.Age)*(-0.004)
        c = c[abs(c.nWBV - pred) <= 0.02]
        for _, x in c.iterrows(): hits.append((s, x.ID, r["M/F"], r.Age, x.Age, r.eTIV, x.eTIV, r.nWBV, x.nWBV, r.CDR, x.CDR))
    return pd.DataFrame(hits, columns="o2 o1 sex age2 age1 etiv2 etiv1 nwbv2 nwbv1 cdr2 cdr1".split())
real = match(o1, o2)
print("candidate matches:", len(real), "unique OASIS-2 subj:", real.o2.nunique())
nulls = [len(match(o1, o2, shift=f)) for f in (0.94, 0.96, 1.04, 1.06)]
print("null (eTIV shifted ±4-6%) match counts:", nulls)
print(real.head(15).to_string())
