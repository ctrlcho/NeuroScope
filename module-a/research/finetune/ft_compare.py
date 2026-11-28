"""추가 학습 전(cohort_final) vs 후(ft_cv): 198명, 같은 위치 추정, 같은 ICV, 분할 모델만 다름 → ft_summary.json"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json
sys.path[:0] = [RESEARCH + "/norm"]
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from norm_table import zscores, auc

cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv")[["ID", "Age", "M/F", "CDR"]]
fs = pd.read_csv(RESEARCH + "/fs/fs_aseg_volumes.csv")[["ID", "hip"]]
b = pd.read_csv(RESEARCH + "/pipeline/cohort_final.csv")[["ID", "src", "L", "R", "ICV", "dice_L", "dice_R"]]
f = pd.read_csv(RESEARCH + "/finetune/ft_cv.csv")[["ID", "L", "R", "dice_L", "dice_R"]]
d = b.merge(f, on="ID", suffixes=("_b", "_f"), validate="1:1").merge(cl, on="ID").merge(fs, on="ID", how="left")
assert len(d) == 198, len(d)
d["sexM"] = (d["M/F"] == "M").astype(int); d["grp"] = np.where(d.CDR == 0, "CN", np.where(d.CDR == 0.5, "CDR0.5", "CDR>=1"))
G, T = ["CN", "CDR0.5", "CDR>=1"], ["CN vs AD", "CN vs CDR0.5", "CN vs 전체"]
out = {}; sc = {}
for t, name in (("b", "기존(MSD만)"), ("f", "추가 학습")):
    d[f"A_{t}"] = d[f"L_{t}"] + d[f"R_{t}"]
    sc[f"{name} 비율 부피/ICV"] = (d[f"A_{t}"] / d.ICV).to_numpy()
    sc[f"{name} z (나이, 성별, ICV)"] = zscores(d, f"A_{t}", ["Age", "sexM", "ICV"])[0]
    m = d[d.src == "mgz"]; dm = (m[f"dice_L_{t}"] + m[f"dice_R_{t}"]) / 2
    out[name] = {"dice": round(dm.mean(), 3), **{f"dice_{g}": round(dm[m.grp == g].mean(), 3) for g in G},
                 "vol_r_fs": round(np.corrcoef(m[f"A_{t}"], m.hip)[0, 1], 3), "vol_ratio_fs": round((m[f"A_{t}"] / m.hip).mean(), 3)}
tab = pd.DataFrame({k: {t: round(auc(d, s, t), 3) for t in T} for k, s in sc.items()}).T
e = d[d.src == "mgz"].reset_index(drop=True)
tab189 = pd.DataFrame({k: {t: round(auc(e, s, t), 3) for t in T} for k, s in
                       {"기존 비율": e.A_b / e.ICV, "추가 학습 비율": e.A_f / e.ICV, "FreeSurfer 비율(hip/ICV)": e.hip / e.ICV}.items()}).T
rng = np.random.default_rng(0); diff = {}
for kind in ("비율 부피/ICV", "z (나이, 성별, ICV)"):
    for t in T:
        msk = {"CN vs AD": d.grp != "CDR0.5", "CN vs CDR0.5": d.grp != "CDR>=1", "CN vs 전체": pd.Series(True, index=d.index)}[t].to_numpy()
        y = (d.CDR[msk] > 0).astype(int).to_numpy(); s0 = -sc[f"기존(MSD만) {kind}"][msk]; s1 = -sc[f"추가 학습 {kind}"][msk]; bs = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s0[i]))
        diff[f"{kind} | {t}"] = [round(np.mean(bs), 3), round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)]
out["auc_198"] = tab.to_dict("index"); out["auc_189_vs_fs"] = tab189.to_dict("index"); out["auc_diff_ft_minus_base"] = diff
json.dump(out, open(RESEARCH + "/finetune/ft_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("기존(MSD만)", "추가 학습")}, ensure_ascii=False, indent=1))
print("\n198명 AUC\n" + tab.to_string()); print("\n189명 (FreeSurfer와 같은 사람)\n" + tab189.to_string())
print("\n추가 학습 - 기존 AUC 차이 [평균, 95% CI]"); [print(" ", k, v) for k, v in diff.items()]

# 리포트가 추가 학습 모델을 쓰므로 정상 기준표도 추가 학습 부피(교차검증)로 다시 맞춤 (기존 것은 .msd.json으로 보관)
import os, shutil
from scipy import stats
from norm_table import fit
NP = RESEARCH + "/norm/norm_model_final.json"
if not os.path.exists(NP.replace(".json", ".msd.json")): shutil.copy(NP, NP.replace(".json", ".msd.json"))
nm = json.load(open(NP)); cn = d[d.CDR == 0]; cols = ["Age", "sexM", "ICV"]
for key, y in (("total", "A_f"), ("L", "L_f"), ("R", "R_f")):
    bb, sd = fit(cn, y, cols); nm[key] = {"y": y, "cols": cols, "coef": [float(x) for x in bb], "sd": float(sd)}
asym = 100 * (cn.L_f - cn.R_f) / ((cn.L_f + cn.R_f) / 2)
nm["asym_cn"] = {"mean": float(asym.mean()), "sd": float(asym.std()), "p2.5": float(np.percentile(asym, 2.5)), "p97.5": float(np.percentile(asym, 97.5))}
z = sc["추가 학습 z (나이, 성별, ICV)"]; zc = z[d.CDR.to_numpy() == 0]
nm["check"] = {"cn_z_sd_loo": round(float(zc.std()), 2), "cn_below_p5": round(float(np.mean(stats.norm.cdf(zc) < .05)), 3),
               **{f"{g}_below_p5": round(float(np.mean(stats.norm.cdf(z[(d.grp == g).to_numpy()]) < .05)), 2) for g in G[1:]},
               **{f"{g}_below_p16": round(float(np.mean(z[(d.grp == g).to_numpy()] < -1)), 2) for g in G[1:]}}
nm["volume_source"] = "OASIS 추가 학습 U-Net, 사람 단위 5-fold 교차검증 부피(자기를 안 본 모델)"
json.dump(nm, open(NP, "w"), ensure_ascii=False, indent=1)
print("\n정상 기준표 갱신:", [round(x, 2) for x in nm["total"]["coef"]], "SD", round(nm["total"]["sd"], 1), "| 비대칭", {k: round(v, 1) for k, v in nm["asym_cn"].items()}, "|", nm["check"])
