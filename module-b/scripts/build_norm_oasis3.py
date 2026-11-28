#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh.paths import NORM_PATH  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS_CSV = os.path.expanduser("~/0_repos/ku/oasis3_clinical/OASIS3_data_files/scans/FS-Freesurfer_output/"
                            "resources/csv/files/OASIS3_Freesurfer_output.csv")
EPS_ML = 0.1
Z_CUT = 1.645
SCANNERS = ["TrioTim"]
MAX_CDR_GAP_DAYS = 365
MIN_SCANNER_N = 30
COLS = ["age", "sexM", "icv_cm3"] + [f"scanner:{s}" for s in SCANNERS]


def design(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(d)), d.age, d.sexM, d.icv_cm3]
                           + [(d.scanner == s).astype(float) for s in SCANNERS])


def fit(X: np.ndarray, y: np.ndarray) -> tuple:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return b, float(np.sqrt(r @ r / (len(y) - X.shape[1])))


def loo_z(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        b, sd = fit(X[keep], y[keep])
        z[i] = (y[i] - X[i] @ b) / sd
    return z


def summary(z: np.ndarray) -> dict:
    return {"n": int(len(z)), "mean": float(z.mean()), "sd": float(z.std(ddof=1)),
            "frac_above_cut": float((z > Z_CUT).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "out", "oasis3_merged.csv"))
    ap.add_argument("--fs", default=FS_CSV)
    ap.add_argument("--out", default=NORM_PATH)
    a = ap.parse_args()

    d = pd.read_csv(a.merged)
    if {"days", "subject"} <= set(d.columns):
        d = d.sort_values("days").drop_duplicates("subject")
    if "b_usable" in d.columns:
        d = d[d.b_usable.astype(bool)]
    if "cdr_gap_days" in d.columns:
        d = d[d.cdr_gap_days <= MAX_CDR_GAP_DAYS]
    icv_source = "모듈 A 두개내 부피 (cm3)"
    if "icv_cm3" not in d.columns:
        fs = pd.read_csv(a.fs, usecols=["MR_session", "IntraCranialVol"]).drop_duplicates("MR_session")
        d = d.merge(fs.rename(columns={"MR_session": "session"}), on="session", how="left")
        d["icv_cm3"] = d.IntraCranialVol / 1000.0
        icv_source = "OASIS-3 FreeSurfer IntraCranialVol (cm3)"
    d["sexM"] = d.sex.isin([1, "M"]).astype(float)
    cn = d[(d.cdr == 0)].dropna(subset=["age", "sex", "icv_cm3", "wmh_ml"]).reset_index(drop=True)
    if (d.wmh_ml <= 0).any():
        print(f"병변 부피 0 인 사람 {int((d.wmh_ml <= 0).sum())}명 (eps {EPS_ML} mL 로 처리)")

    X, y = design(cn), np.log(cn.wmh_ml.to_numpy() + EPS_ML)
    b, sd = fit(X, y)
    r = y - X @ b
    sd_scanner = {}
    for sc in sorted(cn.scanner.unique()):
        m = (cn.scanner == sc).to_numpy()
        if m.sum() >= MIN_SCANNER_N:
            sd_scanner[sc] = float(np.sqrt((r[m] ** 2).sum() / (m.sum() - 1)))
    zl = loo_z(X, y) * sd / cn.scanner.map(sd_scanner).fillna(sd).to_numpy()
    rho, p = stats.spearmanr(cn.age, y)
    check = {"all": summary(zl)}
    for sc in sd_scanner:
        check[sc] = summary(zl[(cn.scanner == sc).to_numpy()])

    out = {"lesion_volume_ml": {"y": "log(lesion_volume_ml + eps)", "eps": EPS_ML, "cols": COLS,
                                "coef": [float(v) for v in b], "sd": sd, "sd_by_scanner": sd_scanner},
           "age_range": [int(np.floor(cn.age.min())), int(np.ceil(cn.age.max()))],
           "n_cn": int(len(cn)),
           "reference": "OASIS-3 정상(CDR 0), 3T",
           "selection": f"사람당 첫 세션, FLAIR + T1 이 있는 세션, 영상과 {MAX_CDR_GAP_DAYS}일 이내 CDR",
           "segmentation": "fixed_ref 정규화 (wmh/ref_o3.json)",
           "icv_source": icv_source,
           "scanner_base": "Biograph_mMR",
           "scanners": sorted(cn.scanner.unique().tolist()),
           "z_cut": Z_CUT,
           "age_rho_cn": {"rho": float(rho), "p": float(p)},
           "loo_check": check}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"정상인 n={out['n_cn']}, 나이 {out['age_range'][0]}~{out['age_range'][1]}세")
    print(f"log(부피 + {EPS_ML}) = {b[0]:.3f} {b[1]:+.4f}×나이 {b[2]:+.3f}×남성 {b[3]:+.5f}×ICV "
          f"{b[4]:+.3f}×TrioTim, SD {sd:.3f} (장비별 " + ", ".join(f"{k} {v:.3f}" for k, v in sd_scanner.items()) + ")")
    print(f"정상인 나이 vs log(부피) Spearman ρ {rho:+.3f} (p {p:.1e})")
    for k, v in check.items():
        print(f"자기 제외 z [{k}] n={v['n']} 평균 {v['mean']:+.3f} SD {v['sd']:.3f} "
              f"z>{Z_CUT} {100 * v['frac_above_cut']:.1f}%")
    print("->", a.out)


if __name__ == "__main__":
    main()
