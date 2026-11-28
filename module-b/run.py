#!/usr/bin/env python3
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wmh.report import analyze  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="모듈 B: FLAIR 백질 고신호강도(WMH) 정량화")
    ap.add_argument("flair", help="FLAIR NIfTI (옆에 BIDS json 이 있으면 장비, 슬라이스 간격을 읽음)")
    ap.add_argument("t1", help="같은 세션의 T1 NIfTI")
    ap.add_argument("--age", type=float)
    ap.add_argument("--sex", help="M / F")
    ap.add_argument("--icv", type=float, help="두개내 부피 cm3 (모듈 A 또는 FreeSurfer eTIV)")
    ap.add_argument("--ventricles", help="모듈 C 뇌실 마스크 (T1 격자)")
    ap.add_argument("--out", help="결과 폴더 (report.json, wmh_mask.nii.gz)")
    a = ap.parse_args()
    rep = analyze(a.flair, a.t1, age=a.age, sex=a.sex, icv_cm3=a.icv,
                  ventricle_mask=a.ventricles, out_dir=a.out)
    print(json.dumps({k: rep[k] for k in ("wmh", "normative", "reference_only", "qc", "runtime_s")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
