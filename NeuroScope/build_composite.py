import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = {"hippocampus": "a_z", "wmh": "b_z", "ventricle": "c_z"}
BAD_SIGN = {"hippocampus": -1.0, "wmh": 1.0, "ventricle": 1.0}
NAMES = {"hippocampus": "해마", "wmh": "백질 병변", "ventricle": "뇌실"}
MAX_CDR_GAP_DAYS = 365
CUT = 1.645


def fit_same_direction(x, y, keys):
    keys = list(keys)
    while True:
        m = LogisticRegression().fit(x[keys], y)
        bad = dict(zip(keys, m.coef_[0] * [BAD_SIGN[k] for k in keys]))
        worst = min(bad, key=bad.get)
        if bad[worst] > 0 or len(keys) == 1:
            return m, keys
        keys.remove(worst)


def cv_auc(x, y, repeats):
    return float(np.mean([roc_auc_score(y, cross_val_predict(
        LogisticRegression(), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=r),
        method="decision_function")) for r in range(repeats)]))


def main():
    ap = argparse.ArgumentParser(description="종합 점수 기준 만들기 (summary.csv → composite_model.json)")
    ap.add_argument("summary_csv")
    ap.add_argument("--out", default=os.path.join(HERE, "composite_model.json"))
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()

    d = pd.read_csv(a.summary_csv)
    d = d[(d.cdr_gap_days <= MAX_CDR_GAP_DAYS) & d.a_usable & d.b_usable & d.c_usable]
    d = d.dropna(subset=list(COLS.values()) + ["cdr"])
    x = d[list(COLS.values())].set_axis(list(COLS), axis=1)
    y = (d.cdr >= 0.5).astype(int).to_numpy()
    m, used = fit_same_direction(x, y, COLS)
    dropped = [k for k in COLS if k not in used]
    auc = {"hippocampus": cv_auc(x[["hippocampus"]], y, a.repeats), "all": cv_auc(x, y, a.repeats),
           "used": cv_auc(x[used], y, a.repeats)}

    score = m.decision_function(x[used])
    cn = score[y == 0]
    z = (score - cn.mean()) / cn.std(ddof=1)
    note = (f"{', '.join(NAMES[k] for k in used)} z를 합친 점수 (OASIS-3 정상 {int((y == 0).sum())}명 대비, "
            f"교차검증 AUC {auc['used']:.2f}, 해마만 {auc['hippocampus']:.2f})")
    if dropped:
        note += f". {', '.join(NAMES[k] for k in dropped)}은 해마와 겹쳐 뺌"
    out = {"cols": used, "coef": [float(v) for v in m.coef_[0]], "intercept": float(m.intercept_[0]),
           "cn_mean": float(cn.mean()), "cn_sd": float(cn.std(ddof=1)),
           "dropped": dropped, "corr_bad_direction": (x * pd.Series(BAD_SIGN)).corr().round(3).to_dict(),
           "n_cn": int((y == 0).sum()), "n_impaired": int(y.sum()),
           "target": "정상(CDR 0) vs 인지저하(CDR 0.5 이상), 영상과 365일 이내 CDR",
           "cv_auc": auc, "cv": f"5겹 교차검증 {a.repeats}번 평균",
           "check": {"cn_above_cut_pct": float(100 * (z[y == 0] > CUT).mean()),
                     "impaired_above_cut_pct": float(100 * (z[y == 1] > CUT).mean())},
           "note": note}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"사용 {len(d)}명 (정상 {out['n_cn']}, 인지저하 {out['n_impaired']})")
    print("계수: " + ", ".join(f"{k} {v:+.3f}" for k, v in zip(out["cols"], out["coef"])))
    print(f"교차검증 AUC: 해마만 {auc['hippocampus']:.3f}, 세 지표 {auc['all']:.3f}, 쓴 지표 {auc['used']:.3f}"
          + (f" (뺀 지표: {', '.join(dropped)})" if dropped else ""))
    print(f"종합 z > {CUT}: 정상 {out['check']['cn_above_cut_pct']:.1f}%, "
          f"인지저하 {out['check']['impaired_above_cut_pct']:.1f}%")
    print("->", a.out)


if __name__ == "__main__":
    main()
