"""정상 기준(z): log(뇌실 부피) ~ 나이 + 성별 + log(HD-BET 뇌 마스크 부피), 정상인(CDR 0)으로 맞춘 기준표를 쓴다."""
import datetime
import json
import os

import numpy as np
from scipy import stats

NORM_PATH = os.path.join(os.path.dirname(__file__), "norm_model_c.json")
COLS = ["age", "sexM", "log_brain_mask_ml"]


def load_norm(path=NORM_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sex_m(sex):
    if sex is None:
        return None
    return int(str(sex).strip().upper().startswith("M"))


def _design(age, sexm, mask_ml):
    age, sexm, mask_ml = (np.atleast_1d(np.asarray(v, float)) for v in (age, sexm, mask_ml))
    return np.column_stack([np.ones(len(age)), age, sexm, np.log(mask_ml)])


def normative(volume_ml, brain_mask_ml, age, sex, norm=None):
    if norm is None:
        if not os.path.exists(NORM_PATH):
            return {"z": None, "percentile": None, "expected": None, "reference": None, "age_in_range": None}
        norm = load_norm()
    m = norm["ventricle_volume_ml"]
    lo, hi = norm["age_range"]
    out = {"z": None, "percentile": None, "expected": None,
           "reference": f"{norm['reference']} {lo:g}~{hi:g}세, n={norm['n_cn']}", "age_in_range": None}
    sexm = sex_m(sex)
    if age is None or sexm is None or not volume_ml or not brain_mask_ml:
        return out
    pred = float((_design(age, sexm, brain_mask_ml) @ np.asarray(m["coef"]))[0])
    z = (np.log(volume_ml) - pred) / m["sd"]
    out.update(z=float(z), percentile=float(stats.norm.cdf(z) * 100), expected=float(np.exp(pred)),
               age_in_range=bool(lo <= age <= hi))
    return out


def fit(volume_ml, brain_mask_ml, age, sexm):
    X = _design(age, sexm, brain_mask_ml)
    y = np.log(np.asarray(volume_ml, float))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    sd = float(np.sqrt(((y - X @ b) ** 2).sum() / (len(y) - X.shape[1])))
    return b, sd


def zscores(volume_ml, brain_mask_ml, age, sexm, b, sd):
    return (np.log(np.asarray(volume_ml, float)) - _design(age, sexm, brain_mask_ml) @ b) / sd


def loo_z(volume_ml, brain_mask_ml, age, sexm, folds=10, seed=0):
    from sklearn.model_selection import KFold
    v, mk, a, s = (np.asarray(x, float) for x in (volume_ml, brain_mask_ml, age, sexm))
    z = np.empty(len(v))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(v):
        b, sd = fit(v[tr], mk[tr], a[tr], s[tr])
        z[te] = zscores(v[te], mk[te], a[te], s[te], b, sd)
    return z


def build_reference(volume_ml, brain_mask_ml, age, sexm, reference, selection, **meta):
    b, sd = fit(volume_ml, brain_mask_ml, age, sexm)
    z = loo_z(volume_ml, brain_mask_ml, age, sexm)
    age = np.asarray(age, float)
    return {
        "ventricle_volume_ml": {"y": "log(ventricle_volume_ml)", "cols": COLS,
                                "coef": [float(x) for x in b], "sd": sd},
        "age_range": [round(float(age.min()), 1), round(float(age.max()), 1)],
        "n_cn": int(len(age)),
        "reference": reference,
        "selection": selection,
        "icv_source": "HD-BET 뇌 마스크 부피 (mL)",
        "z_cut": 1.645,
        "loo_check": {"folds": 10, "z_mean": round(float(z.mean()), 3), "z_sd": round(float(z.std(ddof=1)), 3),
                      "above_1645_pct": round(float(100 * (z > 1.645).mean()), 1)},
        "created": datetime.date.today().isoformat(),
        **meta,
    }
