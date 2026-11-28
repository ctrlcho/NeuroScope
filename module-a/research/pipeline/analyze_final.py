"""최종 프로그램으로 처리한 198명(cohort_final.csv) 분석 → 미드텀에 보고할 숫자 + 최종 정상 기준표 저장"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json
sys.path[:0] = [RESEARCH + "/norm"]
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from norm_table import zscores, fit, auc

c = pd.read_csv(RESEARCH + "/pipeline/cohort_final.csv")
cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv")[["ID", "Age", "M/F", "CDR", "eTIV"]]
fs = pd.read_csv(RESEARCH + "/fs/fs_aseg_volumes.csv")[["ID", "hip"]]
d = c.merge(cl, on="ID", validate="1:1").merge(fs, on="ID", how="left")
assert len(d) == 198, len(d)
d["A"] = d.L + d.R; d["sexM"] = (d["M/F"] == "M").astype(int)
d["grp"] = np.where(d.CDR == 0, "CN", np.where(d.CDR == 0.5, "CDR0.5", "CDR>=1"))
out = {}

m = d[d.src == "mgz"]; dm = (m.dice_L + m.dice_R) / 2
out["dice_vs_freesurfer"] = {"mean": round(dm.mean(), 3), **{g: round(dm[m.grp == g].mean(), 3) for g in ["CN", "CDR0.5", "CDR>=1"]}}
out["volume_vs_freesurfer"] = {"r": round(np.corrcoef(m.A, m.hip)[0, 1], 3), "ratio": round((m.A / m.hip).mean(), 3)}
r = d.ICV / d.eTIV
out["icv_vs_oasis_etiv"] = {"r": round(np.corrcoef(d.ICV, d.eTIV)[0, 1], 3), "ratio_mean": round(r.mean(), 3), "ratio_sd": round(r.std(), 3),
                            "n_err_gt10pct": int((abs(r - 1) > .1).sum()), **{f"ratio_{g}": round(r[d.grp == g].mean(), 3) for g in ["CN", "CDR0.5", "CDR>=1"]}}

z_icv = zscores(d, "A", ["Age", "sexM", "ICV"])[0]; z_etiv = zscores(d, "A", ["Age", "sexM", "eTIV"])[0]; z_as = zscores(d, "A", ["Age", "sexM"])[0]
scores = {"정상 기준표 z (나이, 성별, 추정ICV) ★최종": z_icv, "정상 기준표 z (나이, 성별, OASIS eTIV)": z_etiv, "정상 기준표 z (나이와 성별)": z_as,
          "비율 부피/추정ICV": (d.A / d.ICV).to_numpy(), "비율 부피/OASIS eTIV": (d.A / d.eTIV).to_numpy()}
tasks = ["CN vs AD", "CN vs CDR0.5", "CN vs 전체"]
tab = pd.DataFrame({k: {t: round(auc(d, s, t), 3) for t in tasks} for k, s in scores.items()}).T
rng = np.random.default_rng(0); ci = {}
for t in tasks:
    msk = {"CN vs AD": d.grp != "CDR0.5", "CN vs CDR0.5": d.grp != "CDR>=1", "CN vs 전체": pd.Series(True, index=d.index)}[t].to_numpy()
    y = (d.CDR[msk] > 0).astype(int).to_numpy(); s = -z_icv[msk]; b = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): b.append(roc_auc_score(y[i], s[i]))
    ci[t] = [round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3)]
out["auc"] = tab.to_dict("index"); out["auc_final_ci"] = ci
zc = z_icv[d.CDR.to_numpy() == 0]
out["normative_check"] = {"cn_z_sd_loo": round(zc.std(), 2), "cn_below_p5": round(np.mean(stats.norm.cdf(zc) < .05), 3),
                          **{f"{g}_below_p5": round(np.mean(stats.norm.cdf(z_icv[(d.grp == g).to_numpy()]) < .05), 2) for g in ["CDR0.5", "CDR>=1"]},
                          **{f"{g}_below_p16": round(np.mean(z_icv[(d.grp == g).to_numpy()] < -1), 2) for g in ["CDR0.5", "CDR>=1"]}}
f = d.n_flags > 0; fm = f[d.src == "mgz"].to_numpy()
out["qc"] = {"flag_rate": round(f.mean(), 3), **{f"flag_rate_{g}": round(f[d.grp == g].mean(), 3) for g in ["CN", "CDR0.5", "CDR>=1"]},
             "dice_flagged": round(dm[fm].mean(), 3), "dice_unflagged": round(dm[~fm].mean(), 3)}
out["runtime_s"] = {"median": round(d.runtime.median(), 1), "max": round(d.runtime.max(), 1)}

cn = d[d.CDR == 0]; cols = ["Age", "sexM", "ICV"]; nm = {}
for key, y in [("total", "A"), ("L", "L"), ("R", "R")]:
    b, sd = fit(cn, y, cols); nm[key] = {"y": y, "cols": cols, "coef": [float(x) for x in b], "sd": float(sd)}
asym = 100 * (cn.L - cn.R) / ((cn.L + cn.R) / 2)
nm["asym_cn"] = {"mean": float(asym.mean()), "sd": float(asym.std()), "p2.5": float(np.percentile(asym, 2.5)), "p97.5": float(np.percentile(asym, 97.5))}
nm["age_range"] = [int(cn.Age.min()), int(cn.Age.max())]; nm["n_cn"] = int(len(cn)); nm["icv_source"] = "hippo_report 최종 프로그램(아틀라스 9명, 3mm TRSAA, 난수 고정)"
nm["check"] = out["normative_check"]
json.dump(nm, open(RESEARCH + "/norm/norm_model_final.json", "w"), ensure_ascii=False, indent=1)
json.dump(out, open(RESEARCH + "/pipeline/final_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "auc"}, ensure_ascii=False, indent=1)); print(tab.to_string())
