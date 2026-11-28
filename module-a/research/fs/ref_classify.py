"""FreeSurfer 해마 부피로 본 '참조 성능': 우리 파이프라인이 도달해야 할 기준선
- 대상: OASIS-1 MR1, 60세 이상, CDR 있음, FreeSurfer 결과 있음
- 비교: (a) 나이+성별 (b) +nWBV (c) +해마/eTIV (d) +해마/eTIV+nWBV
- 5-fold 층화 교차검증 × 20회 반복, AUC, balanced accuracy, accuracy
"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from scipy import stats

fs = pd.read_csv("fs_aseg_volumes.csv"); cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv")
d = cl.merge(fs, on="ID", how="left")
old = d[(d.Age >= 60) & d.CDR.notna()].copy()
print("60+ with CDR:", len(old), "| FreeSurfer missing:", old.hip.isna().sum(), "→ by CDR", old[old.hip.isna()].CDR.value_counts().sort_index().to_dict())
old = old[old.hip.notna()].copy()
old["sexF"] = (old["M/F"] == "F").astype(int)
old["hip_etiv"] = old.hip / (old.eTIV * 1000) * 1000   # 해마(mm3) / eTIV(mm3) × 1000
old["hipL_etiv"] = old.hip_L / (old.eTIV * 1000) * 1000; old["hipR_etiv"] = old.hip_R / (old.eTIV * 1000) * 1000

print("\n해마/eTIV(‰) by CDR:")
print(old.groupby("CDR").agg(n=("ID","size"), age=("Age","mean"), hip=("hip","mean"), hip_etiv=("hip_etiv","mean"), sd=("hip_etiv","std"), nWBV=("nWBV","mean")).round(3))
cn = old[old.CDR == 0]; 
for c in [0.5, 1.0]:
    g = old[old.CDR >= c] if c == 1.0 else old[old.CDR == c]
    red = (1 - g.hip_etiv.mean() / cn.hip_etiv.mean()) * 100
    dd = (cn.hip_etiv.mean() - g.hip_etiv.mean()) / np.sqrt((cn.hip_etiv.var() + g.hip_etiv.var()) / 2)
    print(f"  CDR {'>=1' if c==1 else c}: CN 대비 {red:.1f}% 감소, Cohen's d = {dd:.2f}")

def cv_eval(df, y, feats, reps=20, seed=0):
    X = df[feats].values; aucs, bas, accs = [], [], []
    for r in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        p = np.zeros(len(y)); 
        for tr, te in skf.split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
            m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, p)); bas.append(balanced_accuracy_score(y, p > 0.5)); accs.append(accuracy_score(y, p > 0.5))
    return np.mean(aucs), np.std(aucs), np.mean(bas), np.mean(accs)

sets = {"나이+성별": ["Age","sexF"], "+nWBV": ["Age","sexF","nWBV"], "+해마/eTIV": ["Age","sexF","hip_etiv"],
        "+해마/eTIV+nWBV": ["Age","sexF","hip_etiv","nWBV"], "해마/eTIV 단독": ["hip_etiv"]}
rows = []
for task, sub, ylab in [("CN vs AD(CDR≥1)", old[(old.CDR == 0) | (old.CDR >= 1)], lambda s: (s.CDR >= 1).astype(int)),
                        ("CN vs CDR0.5", old[old.CDR <= 0.5], lambda s: (s.CDR == 0.5).astype(int)),
                        ("CN vs 전체 치매(CDR≥0.5)", old, lambda s: (s.CDR >= 0.5).astype(int))]:
    y = ylab(sub).values
    triv = max(y.mean(), 1 - y.mean())
    for name, f in sets.items():
        auc, sd, ba, acc = cv_eval(sub, y, f)
        rows.append(dict(task=task, n=f"{(y==0).sum()} vs {(y==1).sum()}", features=name, AUC=round(auc,3), AUC_sd=round(sd,3), bal_acc=round(ba,3), acc=round(acc,3), all_majority_acc=round(triv,3)))
res = pd.DataFrame(rows); res.to_csv("ref_classify_results.csv", index=False)
print("\n", res.to_string(index=False))

# 나이 통제 후에도 남는가 (편상관, CN vs CDR≥0.5 전체)
from numpy.linalg import lstsq
def resid(v, covs):
    A = np.column_stack([np.ones(len(v))] + covs); b = lstsq(A, v, rcond=None)[0]; return v - A @ b
r_raw = stats.spearmanr(old.hip_etiv, old.CDR)
r_part = stats.spearmanr(resid(old.hip_etiv.values, [old.Age.values, old.sexF.values]), resid(old.CDR.values, [old.Age.values, old.sexF.values]))
print(f"\n해마/eTIV vs CDR: ρ={r_raw.correlation:.3f} (p={r_raw.pvalue:.1e}) | 나이와 성별 통제 편상관 ρ={r_part.correlation:.3f} (p={r_part.pvalue:.1e})")
r_n = stats.spearmanr(resid(old.nWBV.values, [old.Age.values, old.sexF.values]), resid(old.CDR.values, [old.Age.values, old.sexF.values]))
print(f"비교 nWBV vs CDR 나이와 성별 통제 편상관 ρ={r_n.correlation:.3f} (p={r_n.pvalue:.1e})")

# 재검사 재현성 (MR1 vs MR2, 20명)
fs["subj"] = fs.ID.str[:9]; fs["sess"] = fs.ID.str[-3:]
w = fs.pivot_table(index="subj", columns="sess", values=["hip", "fs_icv"]).dropna()
pdiff = (w["hip"]["MR2"] - w["hip"]["MR1"]).abs() / w["hip"][["MR1","MR2"]].mean(1) * 100
def icc31(a, b):
    X = np.column_stack([a, b]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)
print(f"\n재검사 {len(w)}명: 해마 부피 차이 중앙값 {pdiff.median():.2f}%, 최대 {pdiff.max():.2f}%, ICC(3,1) = {icc31(w['hip']['MR1'].values, w['hip']['MR2'].values):.3f}")
