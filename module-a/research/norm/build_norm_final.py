"""최종 정상 기준표: 우리가 직접 추정한 두개내 부피(ICV)로 다시 맞춤 → hippo_report가 쓰는 norm_model_final.json

1) FreeSurfer 실패 9명은 원본 영상으로 ICV 추정(icv_raw9.csv, 한 번만)
2) 추정 ICV 검증: OASIS eTIV와 상관, 비율, 그룹(CDR)별 편향
3) 정상 기준표 AUC 비교: 나이+성별 / +OASIS eTIV / +추정 ICV / 기존 비율 (정상인은 leave-one-out)
4) 최종 모델 저장: 합계, 왼쪽, 오른쪽, 정상인 좌우 비대칭 분포, 나이 범위
"""
import sys, os, json
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RESEARCH + "/norm", RESEARCH + "/oasis_apply", RESEARCH + "/pipeline"]
import numpy as np, pandas as pd
from scipy import stats
from norm_table import load, zscores, auc, fit
H = RESEARCH + "/norm/"

def icv_raw9():
    p = H + "icv_raw9.csv"
    if os.path.exists(p): return pd.read_csv(p)
    from icv_est import estimate_icv
    from io_t1 import load_t1
    import glob
    loc = pd.read_csv(RESEARCH + "/oasis_apply/raw_loc_failed.csv"); rows = []
    for sid in loc.ID.unique():
        f = glob.glob(RESEARCH + f"/data/OASIS/OASIS-1/Raw/*/{sid}/PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.img")[0]
        I, _ = load_t1(f); hz = loc[loc.ID == sid].groupby("side").z.median().mean()
        rows += [(sid, a, v) for a, v in estimate_icv(I, hz)]; print(sid, flush=True)
    e = pd.DataFrame(rows, columns=["ID", "atlas", "icv"]); e.to_csv(p, index=False); return e

if __name__ == "__main__":
    e = pd.concat([pd.read_csv(H + "icv_est.csv"), icv_raw9()])
    g = e.groupby("ID").icv; icv = pd.DataFrame({"ICV": g.median(), "icv_iqr": (g.quantile(.75) - g.quantile(.25)) / g.median()})
    d = load().merge(icv, left_on="ID", right_index=True, how="left", validate="1:1")
    assert d.ICV.notna().all(), d[d.ICV.isna()].ID.tolist()
    r = d.ICV / d.eTIV
    print(f"[ICV 검증] {len(d)}명 | r(추정, OASIS eTIV) = {np.corrcoef(d.ICV, d.eTIV)[0,1]:.3f} | 비율 평균 {r.mean():.3f}, SD {r.std():.3f} | |오차|>10% {int((abs(r-1)>.1).sum())}명")
    print("  그룹별 비율(추정/eTIV):", d.assign(r=r).groupby("grp").r.agg(["mean", "std"]).round(3).to_dict("index"))
    print("  비율 vs CDR Spearman:", round(stats.spearmanr(r, d.CDR).correlation, 3), "| 원본 경로 9명 비율:", r[d.src == "raw"].round(3).tolist())

    d["A_ie"] = d.A / d.ICV
    scores = {"기존 비율 부피/eTIV": d.A_e.to_numpy(), "비율 부피/추정ICV": d.A_ie.to_numpy()}
    for name, cols in {"z 나이+성별": ["Age", "sexM"], "z 나이+성별+eTIV(OASIS)": ["Age", "sexM", "eTIV"], "z 나이+성별+추정ICV": ["Age", "sexM", "ICV"]}.items():
        scores[name] = zscores(d, "A", cols)[0]
    tab = pd.DataFrame({k: {t: round(auc(d, s, t), 3) for t in ["CN vs AD", "CN vs CDR0.5", "CN vs 전체"]} for k, s in scores.items()}).T
    print("\n[AUC]"); print(tab.to_string()); tab.to_csv(H + "norm_final_results.csv")

    cn = d[d.CDR == 0]; cols = ["Age", "sexM", "ICV"]; out = {}
    for key, y in [("total", "A"), ("L", "fix_vol_L"), ("R", "fix_vol_R")]:
        b, sd = fit(cn, y, cols); out[key] = {"y": y, "cols": cols, "coef": [float(x) for x in b], "sd": float(sd)}
    asym = 100 * (cn.fix_vol_L - cn.fix_vol_R) / ((cn.fix_vol_L + cn.fix_vol_R) / 2)
    out["asym_cn"] = {"mean": float(asym.mean()), "sd": float(asym.std()), "p2.5": float(np.percentile(asym, 2.5)), "p97.5": float(np.percentile(asym, 97.5))}
    out["age_range"] = [int(cn.Age.min()), int(cn.Age.max())]; out["n_cn"] = int(len(cn)); out["icv_source"] = "atlas scaling, 9 atlases, 3mm TRSAA"
    zall = zscores(d, "A", cols)[0]; z = zall[d.CDR.to_numpy() == 0]
    out["check"] = {"cn_z_sd_loo": float(z.std()), "cn_below_p5": float(np.mean(stats.norm.cdf(z) < .05))}
    json.dump(out, open(H + "norm_model_final.json", "w"), ensure_ascii=False, indent=1)
    b = out["total"]["coef"]
    print(f"\n[최종 모델] 부피 = {b[0]:.0f} {b[1]:+.1f}×나이 {b[2]:+.0f}×남성 {b[3]:+.2f}×ICV, SD {out['total']['sd']:.0f} | 정상 비대칭 {asym.mean():+.1f}% (95% 범위 {out['asym_cn']['p2.5']:+.1f}~{out['asym_cn']['p97.5']:+.1f}%)")
    print(f"  정상인 LOO z SD {out['check']['cn_z_sd_loo']:.2f}, 하위 5% 미만 {out['check']['cn_below_p5']:.3f}")
    for gname in ["CDR0.5", "CDR>=1"]:
        zg = zall[(d.grp == gname).to_numpy()]
        print(f"  {gname}: z 평균 {zg.mean():+.2f}, 하위 5% 미만 {np.mean(stats.norm.cdf(zg) < .05):.2f}, 하위 16% 미만 {np.mean(zg < -1):.2f}")
