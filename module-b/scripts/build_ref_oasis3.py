#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wmh import io_oasis3 as io                      # noqa: E402
from wmh.config import Config                        # noqa: E402
from wmh.paths import REF_PATH                       # noqa: E402
from analyze_oasis3 import _num, load_clinical, nearest  # noqa: E402
from run_oasis3 import CACHE, run_one                    # noqa: E402

MIN_N = 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinical", default=os.path.expanduser("~/0_repos/ku/oasis3_clinical"))
    ap.add_argument("--max_age", type=float, default=65.0)
    ap.add_argument("--out", default=REF_PATH)
    a = ap.parse_args()

    visits, demo, _ = load_clinical(a.clinical)
    sess = [sf for sf in io.list_sessions() if os.path.exists(io.cache_key(CACHE, sf.label))]
    rows = []
    for i, sf in enumerate(sess, 1):
        cfg = Config.for_flair_slices(io.slice_mm(sf.flair_json), norm="nawm_z_lower")
        row, _, _ = run_one(sf, cfg, save_mask=False)
        ae = _num(demo.get(row["subject"], {}).get("age_entry"))
        age = ae + row["days"] / 365.25 if ae is not None else None
        cdr, _ = nearest(visits.get(row["subject"]), row["days"], "cdr")
        rows.append(dict(scanner=row["scanner"], age=age, cdr=cdr,
                         ratio=row["nawm_peak"] / row["gm_peak"],
                         sigma=row["nawm_sigma"] / row["gm_peak"]))
        print(f"\r  {i}/{len(sess)}", end="", flush=True)
    print()

    ref = [r for r in rows if r["age"] is not None and r["age"] < a.max_age and r["cdr"] == 0]
    if len(ref) < MIN_N:
        raise SystemExit(f"기준 집단이 {len(ref)}명뿐입니다 ({MIN_N}명 이상 필요).")

    def summ(g: list) -> dict:
        return dict(ratio=float(np.median([r["ratio"] for r in g])),
                    sigma=float(np.median([r["sigma"] for r in g])),
                    n=len(g))

    out = {"_pooled": summ(ref), "_rule": f"age < {a.max_age}, CDR 0, 장비별 {MIN_N}명 미만이면 전체",
           "_reference": "OASIS-3 정상(CDR 0), 3T, 사람당 첫 세션"}
    for sc in sorted({r["scanner"] for r in rows}):
        g = [r for r in ref if r["scanner"] == sc]
        out[sc] = summ(g) if len(g) >= MIN_N else dict(out["_pooled"], pooled=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:14s} n={v['n']:3d} NAWM/GM {v['ratio']:.3f} sigma/GM {v['sigma']:.4f}"
                  + (" (전체 기준)" if v.get("pooled") else ""))
    print("->", a.out)


if __name__ == "__main__":
    main()
