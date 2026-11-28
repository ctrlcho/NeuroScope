"""정상 기준표: OASIS-1 정상(CDR 0, 60세 이상)으로 해마 부피를 나이, 성별, 머리크기로 예측하는 회귀 → z, 백분위

평가 규칙(누수 방지): 정상인 본인의 z는 자기를 뺀 정상인으로 만든 모델로 계산(leave-one-out),
환자의 z는 정상 전원으로 만든 모델로 계산. AUC는 -z로 CN vs 환자.
"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

D = RESEARCH + "/oasis_apply/"

def load():
    f = pd.read_csv(D + "oasis_full198_auto.csv")
    lr = pd.concat([pd.read_csv(D + "oasis_merged_auto.csv")[["ID", "fix_vol_L", "fix_vol_R"]],
                    pd.read_csv(D + "raw_auto_failed.csv")[["ID", "fix_vol_L", "fix_vol_R"]]])
    d = f.merge(lr, on="ID", validate="1:1")
    assert len(d) == 198 and (d.A == d.fix_vol_L + d.fix_vol_R).all()
    d["sexM"] = (d["M/F"] == "M").astype(int)
    return d.reset_index(drop=True)

def X(d, cols):
    return np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])

def fit(d, y, cols):
    A = X(d, cols); b, *_ = np.linalg.lstsq(A, d[y].to_numpy(float), rcond=None)
    sd = (d[y].to_numpy(float) - A @ b).std(ddof=A.shape[1])
    return b, sd

def zscores(d, y, cols):
    cn = d.CDR.to_numpy() == 0
    b, sd = fit(d[cn], y, cols)
    z = (d[y].to_numpy(float) - X(d, cols) @ b) / sd
    for i in np.where(cn)[0]:
        keep = cn.copy(); keep[i] = False
        bi, sdi = fit(d[keep], y, cols)
        z[i] = (d[y].iloc[i] - X(d.iloc[[i]], cols) @ bi)[0] / sdi
    return z, b, sd

def auc(d, s, task):
    m = {"CN vs AD": d.grp != "CDR0.5", "CN vs CDR0.5": d.grp != "CDR>=1", "CN vs 전체": np.ones(len(d), bool)}[task]
    y = (d.CDR[m] > 0).astype(int)
    return roc_auc_score(y, -np.asarray(s)[m])

if __name__ == "__main__":
    d = load()
    models = {  # 이름: (종속변수, 공변량)
        "z: 부피 ~ 나이+성별+eTIV": ("A", ["Age", "sexM", "eTIV"]),
        "z: 부피 ~ 나이+성별": ("A", ["Age", "sexM"]),
        "z: 부피 ~ 나이+eTIV": ("A", ["Age", "eTIV"]),
        "z: 부피/eTIV ~ 나이+성별": ("A_e", ["Age", "sexM"]),
    }
    scores = {"비율 부피/eTIV (기존)": d.A_e.to_numpy()}
    saved = {}
    for name, (y, cols) in models.items():
        z, b, sd = zscores(d, y, cols); scores[name] = z
        saved[name] = {"y": y, "cols": cols, "coef": b.tolist(), "sd": float(sd)}
    # 좌, 우 각각 z → 더 나쁜 쪽
    zl, *_ = zscores(d, "fix_vol_L", ["Age", "sexM", "eTIV"]); zr, *_ = zscores(d, "fix_vol_R", ["Age", "sexM", "eTIV"])
    scores["z: 좌우 중 낮은 쪽 (나이+성별+eTIV)"] = np.minimum(zl, zr)
    scores["z: 좌우 평균 (나이+성별+eTIV)"] = (zl + zr) / 2

    rows = [dict(model=k, task=t, auc=round(auc(d, s, t), 3)) for k, s in scores.items() for t in ["CN vs AD", "CN vs CDR0.5", "CN vs 전체"]]
    r = pd.DataFrame(rows).pivot(index="model", columns="task", values="auc")[["CN vs AD", "CN vs CDR0.5", "CN vs 전체"]]
    print(r.sort_values("CN vs AD", ascending=False).to_string())

    # 기준선 대비 차이의 부트스트랩 CI (CN vs AD, CN vs 전체)
    rng = np.random.default_rng(0); base = "비율 부피/eTIV (기존)"; best = "z: 부피 ~ 나이+성별+eTIV"
    for t in ["CN vs AD", "CN vs 전체"]:
        m = ((d.grp != "CDR0.5") if t == "CN vs AD" else pd.Series(True, index=d.index)).to_numpy()
        y = (d.CDR[m] > 0).astype(int).to_numpy(); s0 = scores[base][m]; s1 = scores[best][m]; diff = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max(): diff.append(roc_auc_score(y[i], -s1[i]) - roc_auc_score(y[i], -s0[i]))
        print(f"{t}: {best} - 기존 비율 = {np.mean(diff):+.3f} [{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]")

    # 기준표가 맞게 만들어졌는지: 정상인의 z 분포(LOO)가 표준정규에 가까운가
    zc = scores[best][d.CDR.to_numpy() == 0]
    print(f"정상인 z: 평균 {zc.mean():+.2f}, 표준편차 {zc.std():.2f}, 하위 5% 미만 비율 {np.mean(stats.norm.cdf(zc) < .05):.3f} (기대 0.05), "
          f"Shapiro p = {stats.shapiro(zc).pvalue:.2f}")
    for g in ["CDR0.5", "CDR>=1"]:
        zg = scores[best][(d.grp == g).to_numpy()]
        print(f"{g}: z 평균 {zg.mean():+.2f}, 하위 5% 미만 비율 {np.mean(stats.norm.cdf(zg) < .05):.2f}")
    b, sd = saved[best]["coef"], saved[best]["sd"]
    print(f"모델({best}): 부피 = {b[0]:.0f} {b[1]:+.1f}×나이 {b[2]:+.0f}×남성 {b[3]:+.2f}×eTIV, 잔차 SD {sd:.0f} mm³ | 정상 나이 {d[d.CDR==0].Age.min()}~{d[d.CDR==0].Age.max()}세")
    r.to_csv(RESEARCH + "/norm/norm_results.csv")
    json.dump(saved, open(RESEARCH + "/norm/norm_model.json", "w"), ensure_ascii=False, indent=1)
