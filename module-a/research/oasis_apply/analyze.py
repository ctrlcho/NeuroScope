import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
u = pd.read_csv("oasis_unet_oracle.csv"); cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv"); fs = pd.read_csv(RESEARCH + "/fs/fs_aseg_volumes.csv")
d = cl.merge(fs, on="ID").merge(u, on="ID"); d["sexF"] = (d["M/F"] == "F").astype(int)
d["U"] = d.unet_L + d.unet_R; d["F"] = d.hip  # FreeSurfer: aseg.stats (partial-volume 보정 전 voxel 수 기반)
d["Fbox"] = d.fs_L + d.fs_R                   # 같은 상자 안 FreeSurfer voxel 수 (검증용)
d["U_e"] = d.U / d.eTIV; d["F_e"] = d.F / d.eTIV
d["grp"] = np.where(d.CDR == 0, "CN", np.where(d.CDR == 0.5, "CDR0.5", "CDR>=1"))
print("n =", len(d), d.grp.value_counts().to_dict(), "| aseg.stats vs 상자 voxel r =", np.corrcoef(d.F, d.Fbox)[0, 1].round(4))

# 1) 일치도
def icc_a1(x, y):
    X = np.column_stack([x, y]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
def icc_c1(x, y):
    X = np.column_stack([x, y]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)
print(f"\n[일치도] 좌+우 부피: r = {np.corrcoef(d.U, d.F)[0,1]:.3f}, ICC 절대일치 = {icc_a1(d.U, d.F):.3f}, ICC 일관성 = {icc_c1(d.U, d.F):.3f}")
print(f"  U-Net/FreeSurfer 비율 평균 {(d.U/d.F).mean():.3f} (U-Net이 {(1-(d.U/d.F).mean())*100:.1f}% 작게 잼), Dice 평균 {((d.dice_L+d.dice_R)/2).mean():.3f}")
g = d.groupby("grp")
print("  그룹별:", pd.DataFrame({"n": g.size(), "Dice": g.apply(lambda x: ((x.dice_L + x.dice_R) / 2).mean()), "U/F 비율": g.apply(lambda x: (x.U / x.F).mean()),
      "r": g.apply(lambda x: np.corrcoef(x.U, x.F)[0, 1])}).round(3).loc[["CN", "CDR0.5", "CDR>=1"]].to_string())
rat = d.U / d.F; print(f"  비율 vs CDR Spearman ρ = {stats.spearmanr(rat, d.CDR).correlation:.3f} (p={stats.spearmanr(rat, d.CDR).pvalue:.3f}), vs 나이 ρ = {stats.spearmanr(rat, d.Age).correlation:.3f}")

# 2) 병의 효과
print("\n[병의 효과] 해마/eTIV, 정상 대비 감소율과 Cohen's d")
for col, name in [("F_e", "FreeSurfer"), ("U_e", "U-Net")]:
    cn = d[d.grp == "CN"][col]; out = []
    for gname in ["CDR0.5", "CDR>=1"]:
        x = d[d.grp == gname][col]; dd = (cn.mean() - x.mean()) / np.sqrt((cn.var() + x.var()) / 2)
        out.append(f"{gname}: {(x.mean()/cn.mean()-1)*100:+.1f}% (d={dd:.2f})")
    rr = stats.spearmanr(d[col], d.CDR).correlation
    A = np.column_stack([np.ones(len(d)), d.Age, d.sexF])
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    rp = stats.spearmanr(res(d[col].values), res(d.CDR.values))
    print(f"  {name:10s} " + " | ".join(out) + f" | ρ(CDR) {rr:.3f}, 나이와 성별 통제 {rp.correlation:.3f} (p={rp.pvalue:.1e})")

# 3) 분류: 특징 하나만(학습 없음) AUC + 부트스트랩 차이
def auc_single(y, s): return roc_auc_score(y, -s)
rng = np.random.default_rng(0)
print("\n[분류 ① 해마/eTIV 하나만, 학습 없이 AUC] (95% 부트스트랩 CI, U-Net-FreeSurfer 차이)")
tasks = {"CN vs AD(CDR≥1)": d[d.grp != "CDR0.5"], "CN vs CDR0.5": d[d.grp != "CDR>=1"], "CN vs 전체(CDR≥0.5)": d}
for t, s in tasks.items():
    y = (s.CDR > 0).astype(int).values; a_f = auc_single(y, s.F_e.values); a_u = auc_single(y, s.U_e.values); diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(s), len(s))
        if y[i].min() == y[i].max(): continue
        diffs.append(auc_single(y[i], s.U_e.values[i]) - auc_single(y[i], s.F_e.values[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  {t:22s} n={(y==0).sum()} vs {(y==1).sum()}: FreeSurfer {a_f:.3f} | U-Net {a_u:.3f} | 차이 {a_u-a_f:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# 4) 분류: 로지스틱 (ref_classify.py와 같은 프로토콜)
def cv(sub, y, feats, reps=20):
    X = sub[feats].values; au, ba, ac = [], [], []
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(y, p)); ba.append(balanced_accuracy_score(y, p > .5)); ac.append(accuracy_score(y, p > .5))
    return np.mean(au), np.std(au), np.mean(ba), np.mean(ac)
rows = []
for t, s in tasks.items():
    y = (s.CDR > 0).astype(int).values
    for name, f in [("나이+성별+nWBV", ["Age", "sexF", "nWBV"]), ("+FreeSurfer 해마", ["Age", "sexF", "F_e"]), ("+U-Net 해마", ["Age", "sexF", "U_e"]),
                    ("+FreeSurfer 해마+nWBV", ["Age", "sexF", "F_e", "nWBV"]), ("+U-Net 해마+nWBV", ["Age", "sexF", "U_e", "nWBV"])]:
        a, sd, b, c = cv(s, y, f); rows.append(dict(task=t, features=name, AUC=round(a, 3), sd=round(sd, 3), bal_acc=round(b, 3), acc=round(c, 3), majority=round(max(y.mean(), 1 - y.mean()), 3)))
r = pd.DataFrame(rows); r.to_csv("oasis_classify_unet_vs_fs.csv", index=False); print("\n[분류 ② 로지스틱, 5-fold×20]"); print(r.to_string(index=False))
d.to_csv("oasis_merged.csv", index=False)
print("\nDice 최저 5명:"); print(d.assign(dm=(d.dice_L + d.dice_R) / 2).nsmallest(5, "dm")[["ID", "Age", "CDR", "dm", "U", "F", "crop_L", "crop_R"]].round(3).to_string(index=False))
