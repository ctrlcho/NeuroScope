"""2단계 분석: FreeSurfer 없이 찾은 위치(auto) vs FreeSurfer 위치를 빌린 결과(oracle, FS중심 고정상자) vs FreeSurfer 자체"""
import numpy as np, pandas as pd, warnings, sys; warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.metrics import roc_auc_score

m = pd.read_csv("oasis_merged.csv"); a = pd.read_csv("oasis_unet_auto2.csv"); fb = pd.read_csv("oasis_unet_fixedbox_44x60x44.csv")
d = m.merge(a, on="ID").merge(fb[["ID", "U2", "dice_L", "dice_R"]].rename(columns={"dice_L": "fbd_L", "dice_R": "fbd_R"}), on="ID")
d["sexF"] = (d["M/F"] == "F").astype(int)
d["A"] = d.fix_vol_L + d.fix_vol_R; d["A0"] = d.c0_vol_L + d.c0_vol_R
for c in ["A", "A0", "U", "U2", "F"]: d[f"{c}_e"] = d[c] / d.eTIV
print("n =", len(d), d.grp.value_counts().to_dict())
L = lambda k: d[[f"{k}_L", f"{k}_R"]].values.ravel()

print("\n[위치] 해마 외접상자 중심까지 거리(mm), 좌우 합쳐 378개")
for k, name in [("err_loc", "아틀라스 추정"), ("err_pick", "U-Net으로 고른 중심")]:
    v = L(k); print(f"  {name:14s} 중앙값 {np.median(v):.1f} | 90% {np.percentile(v, 90):.1f} | 최대 {v.max():.1f} | >8mm {int((v > 8).sum())}개")
print(f"  보정 후보를 고른 경우: {int((L('pick') > 0).sum())}/378, 상자 경계에 닿은 예측: 고른 상자 {int(L('fix_touch').sum())}, 추정 상자 {int(L('c0_touch').sum())}")
print(f"  FreeSurfer 해마가 상자 안에 다 들어온 비율: 고른 상자 {np.mean(L('fix_fs_in') > 0.999):.3f} (평균 {L('fix_fs_in').mean():.4f}), 추정 상자 {np.mean(L('c0_fs_in') > 0.999):.3f}")

print("\n[Dice] (좌우 평균의 사람별 평균)")
dm = lambda k: (d[f"{k}_L"] + d[f"{k}_R"]) / 2
D = pd.DataFrame({"auto(고른 중심)": dm("fix_dice"), "auto(추정 그대로)": dm("c0_dice"), "FS중심 고정상자": dm("fbd"), "oracle(FS 외접상자)": dm("dice"), "grp": d.grp})
print(D.groupby("grp").mean().loc[["CN", "CDR0.5", "CDR>=1"]].round(3).to_string()); print("  전체", D.drop(columns="grp").mean().round(3).to_dict())
for other in ["FS중심 고정상자", "oracle(FS 외접상자)"]:
    diff = D["auto(고른 중심)"] - D[other]; w = stats.wilcoxon(diff)
    print(f"  auto - {other}: 평균 {diff.mean():+.4f}, 중앙값 {diff.median():+.4f}, Wilcoxon p={w.pvalue:.2g}")
print("  Dice 최저 5명:"); print(d.assign(dd=D["auto(고른 중심)"]).nsmallest(5, "dd")[["ID", "grp", "dd", "err_pick_L", "err_pick_R", "spread_L", "spread_R"]].round(3).to_string(index=False))

print("\n[부피 일치] 좌+우")
for c, name in [("A", "auto"), ("A0", "auto(추정 그대로)"), ("U2", "FS중심 고정상자"), ("U", "oracle")]:
    print(f"  {name:16s} r(FS) {np.corrcoef(d[c], d.F)[0,1]:.3f} | r(oracle) {np.corrcoef(d[c], d.U)[0,1]:.3f} | /FS {(d[c]/d.F).mean():.3f} | /FS중심상자 {(d[c]/d.U2).mean():.3f}")

print("\n[병의 효과] 해마/eTIV, 정상 대비 감소율과 Cohen's d, 나이와 성별 통제 편상관(CDR)")
Z = np.column_stack([np.ones(len(d)), d.Age, d.sexF]); res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
for c, name in [("F_e", "FreeSurfer"), ("U_e", "oracle"), ("U2_e", "FS중심 고정상자"), ("A_e", "auto")]:
    cn = d[d.grp == "CN"][c]; out = []
    for g in ["CDR0.5", "CDR>=1"]:
        x = d[d.grp == g][c]; out.append(f"{g} {(x.mean()/cn.mean()-1)*100:+.1f}% (d={(cn.mean()-x.mean())/np.sqrt((cn.var()+x.var())/2):.2f})")
    print(f"  {name:14s} " + " | ".join(out) + f" | 편상관 {stats.spearmanr(res(d[c].values), res(d.CDR.values)).correlation:.3f}")

print("\n[분류] 해마/eTIV 하나만, 학습 없이 AUC (95% 부트스트랩 CI는 auto - 비교대상 차이)")
rng = np.random.default_rng(0); au = lambda y, s: roc_auc_score(y, -s); rows = []
for t, s in {"CN vs AD(CDR≥1)": d[d.grp != "CDR0.5"], "CN vs CDR0.5": d[d.grp != "CDR>=1"], "CN vs 전체": d}.items():
    y = (s.CDR > 0).astype(int).values; base = {c: au(y, s[c].values) for c in ["A_e", "U2_e", "U_e", "F_e"]}
    boots = {c: [] for c in ["U2_e", "U_e", "F_e"]}; aa = []
    for _ in range(2000):
        i = rng.integers(0, len(s), len(s))
        if y[i].min() == y[i].max(): continue
        x = au(y[i], s.A_e.values[i]); aa.append(x)
        for c in boots: boots[c].append(x - au(y[i], s[c].values[i]))
    ci = lambda v: f"[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"
    print(f"  {t:16s} n={(y==0).sum()} vs {(y==1).sum()}: auto {base['A_e']:.3f} ({np.percentile(aa,2.5):.3f}~{np.percentile(aa,97.5):.3f}) | FS중심상자 {base['U2_e']:.3f} 차이 {ci(boots['U2_e'])} | oracle {base['U_e']:.3f} 차이 {ci(boots['U_e'])} | FreeSurfer {base['F_e']:.3f} 차이 {ci(boots['F_e'])}")
    rows.append(dict(task=t, n_cn=int((y == 0).sum()), n_pat=int((y == 1).sum()), auto=base["A_e"], fs_centroid_box=base["U2_e"], oracle=base["U_e"], freesurfer=base["F_e"]))
pd.DataFrame(rows).round(3).to_csv("oasis_auc_auto.csv", index=False)
d.to_csv("oasis_merged_auto.csv", index=False)
