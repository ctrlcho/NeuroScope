"""39명 전체 배치 실행 -> out/results.csv

전처리 캐시(scripts/prep_cache.py)를 쓰므로 수 초 안에 끝난다.
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from _load_cache import cached_subjects, load
from wmh.config import Config
from wmh.segment import hysteresis_grow, cleanup
from wmh.metrics import lesion_metrics, grade_from_load

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = Config.for_modality("t1")

FIELDS = ["sid", "age", "sex", "cdr", "mmse", "etiv", "nwbv", "is_control",
          "wm_peak", "gm_peak", "territory_volume_ml", "lesion_volume_ml",
          "pv_volume_ml", "deep_volume_ml", "lesion_count", "largest_lesion_ml",
          "lesion_load_pct", "grade"]


def main():
    rows = []
    for sid in cached_subjects():
        terr, dev, dvent, vox, meta = load(sid)
        mask = cleanup(hysteresis_grow(dev, terr, cfg.seed_t, cfg.grow_t),
                       vox, cfg.min_lesion_mm3)
        st = lesion_metrics(mask, dvent, terr, vox, cfg.periventricular_mm)
        st["grade"] = grade_from_load(st["lesion_load_pct"], cfg.grade_cuts_pct)
        st.update({k: meta[k] for k in ("age", "sex", "cdr", "mmse", "etiv", "nwbv",
                                        "is_control", "wm_peak", "gm_peak")})
        st["sid"] = sid
        rows.append(st)
        print("%-16s age=%4.0f cdr=%-4s load=%5.2f%%  lesion=%5.2f mL (pv %.2f/deep %.2f) n=%3d"
              % (sid, st["age"], st["cdr"], st["lesion_load_pct"], st["lesion_volume_ml"],
                 st["pv_volume_ml"], st["deep_volume_ml"], st["lesion_count"]), flush=True)
    os.makedirs(f"{W}/out", exist_ok=True)
    with open(f"{W}/out/results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items() if k in FIELDS})
    print(f"\n-> out/results.csv ({len(rows)}명)")


if __name__ == "__main__":
    main()
