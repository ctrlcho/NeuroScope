#!/usr/bin/env python3
"""OASIS-3 세션별 WMH 분할 -> 부피표(CSV) + 마스크(NIfTI).

작동점은 WMH 챌린지 전문가 정답으로 고른 FLAIR 설정이다. OASIS-3 에는 정답이 없으므로
여기서 임계값을 다시 고르지 않는다 - 고를 기준이 없다.
  슬라이스 < 4.5 mm : seed 5.0σ / grow 3.0σ  (챌린지 원본 3 mm 에서 고른 값)
  슬라이스 >= 4.5 mm: seed 5.0σ / grow 2.5σ  (챌린지를 6 mm 로 두껍게 만들어 고른 값,
                      scripts/thick_slice_wmh.py). OASIS-3 FLAIR 는 전부 여기에 해당.
`--grow 3.0` 으로 원래 값을 강제할 수 있다 (비교용).

  python3 scripts/prep_oasis3.py      # 먼저
  python3 scripts/run_oasis3.py       # -> out/oasis3_results.csv, out/oasis3_masks/

마스크는 우리가 만든 파생물이라 공유 가능하다 (OASIS DUA 는 원본 영상 재배포만 금지).
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import io_oasis3 as io                      # noqa: E402
from wmh import pipeline                             # noqa: E402
from wmh.config import Config                        # noqa: E402
from wmh.paths import REF_PATH                       # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(os.environ.get("MODULEB_CACHE", os.path.expanduser("~/mb_cache")), "oasis3")
OUT_CSV = os.path.join(HERE, "out", "oasis3_results.csv")
MASK_DIR = os.path.join(HERE, "out", "oasis3_masks")

COLS = ["session", "subject", "days", "scanner", "slice_mm", "seg_used",
        "brain_ml", "wm_ml", "territory_ml", "wmh_ml", "pv_ml", "deep_ml", "wmh_count",
        "largest_ml", "wmh_load_pct", "wmh_pct_brain", "nawm_peak", "nawm_sigma",
        "gm_peak", "flair_contrast", "reg_mi", "seed_t", "grow_t"]


def run_one(sf, cfg, save_mask=True):
    s = io.load_session(sf, CACHE)
    r = pipeline.run(s.flair, s.seg, None, cfg, s.voxel_mm, s.sid)
    st = r.stats
    wm_ml = s.meta["a_wm"] if s.meta["seg_used"].startswith("atropos") else s.meta["g_wm"]
    gm_pk, wm_pk = st.get("anchor_gm_peak", np.nan), st.get("anchor_wm_peak", np.nan)
    row = dict(session=s.sid, subject=s.subject, days=s.days, scanner=s.scanner,
               slice_mm=s.meta["slice_mm"], seg_used=s.meta["seg_used"],
               brain_ml=s.meta["brain_ml"], wm_ml=wm_ml,
               territory_ml=st["territory_volume_ml"], wmh_ml=st["lesion_volume_ml"],
               pv_ml=st["pv_volume_ml"], deep_ml=st["deep_volume_ml"],
               wmh_count=st["lesion_count"], largest_ml=st["largest_lesion_ml"],
               wmh_load_pct=st["lesion_load_pct"],
               wmh_pct_brain=100.0 * st["lesion_volume_ml"] / s.meta["brain_ml"],
               nawm_peak=wm_pk, nawm_sigma=st.get("anchor_scale", np.nan), gm_peak=gm_pk,
               # FLAIR 에서 GM 이 NAWM 보다 얼마나 밝은가 (대비). 1학기 T1 에서 발견한
               # 'GM-WM 대비 교란'을 FLAIR 에서 다시 보기 위한 변수.
               flair_contrast=(gm_pk - wm_pk) / wm_pk if wm_pk else np.nan,
               reg_mi=s.meta["reg_mi"])
    if save_mask:
        import nibabel as nib
        os.makedirs(MASK_DIR, exist_ok=True)
        lab = np.zeros(r.mask.shape, np.uint8)
        lab[r.mask & (r.dist_vent <= cfg.periventricular_mm)] = 1     # 뇌실주위
        lab[r.mask & (r.dist_vent > cfg.periventricular_mm)] = 2      # 심부
        nib.save(nib.Nifti1Image(lab, s.affine),
                 os.path.join(MASK_DIR, f"{s.sid}_wmh.nii.gz"))
    return row, s, r


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grow", type=float, default=None, help="성장 문턱 강제 (비교용)")
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--legacy", action="store_true",
                    help="예전 방식(nawm_z_upper, 개인 백질 기준)으로 비교용 실행")
    ap.add_argument("--ref", default=REF_PATH)
    a = ap.parse_args()
    ref = None
    if not a.legacy:
        if not os.path.exists(a.ref):
            raise SystemExit("장비별 기준이 없습니다. scripts/build_ref_oasis3.py 먼저.")
        ref = json.load(open(a.ref))
    sess = [sf for sf in io.list_sessions() if os.path.exists(io.cache_key(CACHE, sf.label))]
    if not sess:
        raise SystemExit("전처리된 세션이 없습니다. scripts/prep_oasis3.py 먼저.")
    rows = []
    for sf in sess:
        kw = {"grow_t": a.grow} if a.grow is not None else {}
        sl = io.slice_mm(sf.flair_json)
        if ref is None:
            cfg = Config.for_flair_slices(sl, **kw)
        else:
            r = ref.get(io.scanner_of(sf.flair_json), ref["_pooled"])
            cfg = Config.for_fixed_ref(r["ratio"], r["sigma"], sl, **kw)
        row, _, _ = run_one(sf, cfg, save_mask=a.grow is None and not a.legacy)
        row["seed_t"], row["grow_t"] = cfg.seed_t, cfg.grow_t
        rows.append(row)
        print(f"  {row['session']:20s} {row['scanner']:12s} WMH {row['wmh_ml']:6.2f} mL "
              f"(PV {row['pv_ml']:5.2f} / deep {row['deep_ml']:5.2f}, {row['wmh_count']:3d}개)  "
              f"seg={row['seg_used']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {a.out} ({len(rows)}세션)")


if __name__ == "__main__":
    main()
