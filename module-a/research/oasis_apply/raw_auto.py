"""2단계-다: FreeSurfer 없이 원본 영상(SUBJ_111, Analyze)에서 바로 해마 부피

- 방향: 축0=+A, 축1=+S, 축2=+L (raw_orient.py에서 orig.mgz와 강체 정합 상관 0.98 vs 0.70~0.77로 확인) → RAS로 바꿈
- 대상: FreeSurfer가 실패한 9명 + 검증용 disc1 19명(같은 사람의 orig.mgz 경로 결과와 비교)
- 위치 추정(아틀라스 5명) → seg_auto.run_subject (FreeSurfer 라벨 없이)
"""
import os, sys, glob
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
import numpy as np, pandas as pd, apply_oasis as A
from loc_cache import locate_all
from seg_auto import run_subject
from raw_orient import load_raw_ras

FAILED = ["OAS1_0053_MR1", "OAS1_0110_MR1", "OAS1_0185_MR1", "OAS1_0317_MR1", "OAS1_0352_MR1",
          "OAS1_0373_MR1", "OAS1_0402_MR1", "OAS1_0405_MR1", "OAS1_0430_MR1"]

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "failed"
    if which == "failed": subs = FAILED
    else:
        d = pd.read_csv("oasis_merged.csv"); subs = list(d[d.disc == "disc1"].ID)
    models = A.load_models(); rows, locs = [], []
    for sid in subs:
        I = load_raw_ras(sid, x_is_right=False)
        lr = locate_all(I); locs += [(sid, *x) for x in lr]
        r = run_subject(I, lr, models); r["ID"] = sid; rows.append(r)
        print(sid, {k: r.get(k) for k in ["msd_vol_L", "msd_vol_R", "fix_vol_L", "fix_vol_R", "spread_L", "spread_R", "n_iter_L", "n_iter_R"]}, flush=True)
        pd.DataFrame(rows).to_csv(f"raw_auto_{which}.csv", index=False)
        pd.DataFrame(locs, columns=["ID", "atlas", "side", "x", "y", "z"]).to_csv(f"raw_loc_{which}.csv", index=False)
