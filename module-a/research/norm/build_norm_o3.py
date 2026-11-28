"""OASIS-3 정상인 기준표(2026-11-02, 11-11 장비 항 추가) → hippo/norm_model_o3.json (hippo_report 기본값)

- 대상: OASIS-3 정상(CDR 0), 사람당 첫 세션, 분할 실패 제외. 3T 두 장비(TrioTim, Biograph mMR)
- 부피 = b0 + b1*나이 + b2*남성 + b3*ICV + b4*TrioTim, ICV는 새 방식(icv_est.estimate_icv_brain)
- TrioTim 항(11-11): 항이 없으면 TrioTim 정상인 z가 -0.24, Biograph +0.11로 치우침(B도 같은 항을 씀). 장비 기록 없음은 0(대부분 Biograph 촬영 설정)
- z_min_cut은 장비 항 없는 11-02 값 그대로(결과지에서 쓰지 않음)
- 작은 쪽 z 기준(z_min_cut): 정상인 leave-one-out 작은 쪽 z의 하위 5% 지점
입력: o3/merged_new.csv (o3/analyze_o3.py 6번이 만듦, 개인별 표라 로컬 전용). 출력 json에는 집계값만 들어감.
기존 OASIS-1 기준표(norm_model_final.json)는 그대로 둠, 입력 표가 없어서 새 ICV로 다시 맞출 수 없음.
"""
import json, os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(RESEARCH + "/data/o3/merged_new.csv")
cn = d[d.imp == 0]
X = np.c_[cn.age, (cn.sex == "M").astype(float), cn.icv_new, (cn.scanner == "TrioTim").astype(float)]
out = {}
for key, y in [("total", cn.L + cn.R), ("L", cn.L), ("R", cn.R)]:
    lr = LinearRegression().fit(X, y)
    out[key] = {"cols": ["age", "sexM", "icv", "trio"], "coef": [float(lr.intercept_), *map(float, lr.coef_)],
                "sd": float(np.std(y - lr.predict(X), ddof=X.shape[1] + 1))}
asym = 100 * (cn.L - cn.R) / ((cn.L + cn.R) / 2)
out["asym_cn"] = {"mean": float(asym.mean()), "sd": float(asym.std()), "p2.5": float(np.percentile(asym, 2.5)), "p97.5": float(np.percentile(asym, 97.5))}
out["age_range"] = [int(np.floor(cn.age.min())), int(np.ceil(cn.age.max()))]
out["n_cn"] = int(len(cn))
out["reference"] = "OASIS-3 정상(CDR 0), 3T, 장비 항(TrioTim 여부) 포함"
out["icv_source"] = "estimate_icv_brain: 아틀라스 10명, 3mm, 뇌 주변 마스크, 닮음 정합"
out["z_min_cut"] = float(np.percentile(d.zm_a_new[d.imp == 0], 5))
json.dump(out, open(os.path.join(HERE, "../../hippo/norm_model_o3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
b = out["total"]["coef"]
print(f"n_cn {out['n_cn']}, 나이 {out['age_range']} | 부피 = {b[0]:.0f} {b[1]:+.1f}×나이 {b[2]:+.0f}×남성 {b[3]:+.2f}×ICV {b[4]:+.0f}×TrioTim, SD {out['total']['sd']:.0f}"
      f" | 비대칭 {out['asym_cn']['p2.5']:+.1f}~{out['asym_cn']['p97.5']:+.1f}% | z_min_cut {out['z_min_cut']:.2f}")
