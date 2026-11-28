"""
측정값 표 한 장으로 모듈 C 정상 기준표(norm_model_c.json)를 만든다.

    python scripts/build_norm.py --csv table.csv --out module_c/norm_model_c.json

표에 필요한 열: Age, sex(M/F), CDR, ventricle_volume_ml, brain_mask_volume_ml
CDR 0인 사람으로 기준을 맞추고, CDR 0.5 이상은 구분력(AUC) 확인에만 쓴다.
출력은 기준표 json과 집계 숫자뿐이며 사람별 값은 출력하지 않는다.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from module_c.normative import NORM_PATH, build_reference, loo_z, zscores  # noqa: E402

REQUIRED = ["Age", "sex", "CDR", "ventricle_volume_ml", "brain_mask_volume_ml"]


def _cols(t):
    return t.ventricle_volume_ml.values, t.brain_mask_volume_ml.values, t.Age.values, t.sexM.values


def build(df, reference, selection, **meta):
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"표에 없는 열: {missing}")
    d = df.dropna(subset=REQUIRED)
    d = d[(d.ventricle_volume_ml > 0) & (d.brain_mask_volume_ml > 0)].copy()
    d["sexM"] = d.sex.astype(str).str.strip().str.upper().str.startswith("M").astype(float)
    cn, imp = d[d.CDR == 0], d[d.CDR >= 0.5]
    ref = build_reference(*_cols(cn), reference=reference, selection=selection, **meta)
    check = {"n_used": int(len(d)), "n_cn": int(len(cn)), "n_impaired": int(len(imp))}
    if len(imp):
        from sklearn.metrics import roc_auc_score
        m = ref["ventricle_volume_ml"]
        z_cn = loo_z(*_cols(cn))
        z_imp = zscores(*_cols(imp), np.array(m["coef"]), m["sd"])
        check["impaired_z_mean"] = float(z_imp.mean())
        check["auc"] = float(roc_auc_score(np.r_[np.zeros(len(z_cn)), np.ones(len(z_imp))], np.r_[z_cn, z_imp]))
    return ref, check


def report(ref, check, log=print):
    lc, m = ref["loo_check"], ref["ventricle_volume_ml"]
    log(f"사용 {check['n_used']}명 (정상 {check['n_cn']}, 인지저하 {check['n_impaired']})")
    log(f"기준표: 정상인 {ref['n_cn']}명, 나이 {ref['age_range'][0]}~{ref['age_range'][1]}세")
    log(f"자기 제외 정상인 z: 평균 {lc['z_mean']:+.2f}, 표준편차 {lc['z_sd']:.2f}, z > 1.645 {lc['above_1645_pct']:.1f}%")
    if "auc" in check:
        log(f"인지저하 z 평균 {check['impaired_z_mean']:+.2f}, AUC {check['auc']:.3f}")
    log("계수: " + ", ".join(f"{c}={b:.4g}" for c, b in zip(["intercept"] + m["cols"], m["coef"])) + f", sd={m['sd']:.4f}")


def main():
    ap = argparse.ArgumentParser(description="모듈 C 정상 기준표 만들기")
    ap.add_argument("--csv", required=True, help="측정값 표 (Age, sex, CDR, ventricle_volume_ml, brain_mask_volume_ml)")
    ap.add_argument("--out", default=NORM_PATH, help="기준표 json 저장 경로")
    ap.add_argument("--reference", default="OASIS-3 정상(CDR 0), 3T", help="기준 데이터 이름")
    ap.add_argument("--selection", default="사람당 첫 T1+FLAIR 세션, 영상과 365일 이내 CDR", help="대상 선정 기준")
    ap.add_argument("--max-cdr-gap", type=float, default=365, help="cdr_gap_days 열이 있으면 이 일수 이내만 사용")
    ap.add_argument("--hdbet-version", default=None)
    ap.add_argument("--no-tta", action="store_true", help="HD-BET을 TTA 없이 돌린 결과일 때")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).rename(columns={"age": "Age", "cdr": "CDR", "ventricle_ml": "ventricle_volume_ml",
                                              "brain_mask_ml": "brain_mask_volume_ml"})
    if "c_usable" in df:
        df = df[df.c_usable.astype(bool)]
    if "cdr_gap_days" in df:
        df = df[df.cdr_gap_days <= args.max_cdr_gap]
    if args.hdbet_version is None:
        from module_c.pipeline import hdbet_version
        args.hdbet_version = hdbet_version()
    ref, check = build(df, args.reference, args.selection, hdbet_version=args.hdbet_version, hdbet_tta=not args.no_tta)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)
    report(ref, check)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
