#!/usr/bin/env python3
"""thick_slice_wmh.py 결과 요약 -> out/thick_slice_summary.json (+ 화면 출력)."""
import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OP = "5.0/3.0"


def main():
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, "out", "thick_slice", "raw*.json"))):
        for r in json.load(open(p)):
            rows[r["rel"]] = r                    # 겹친 파일이 있어도 한 명은 한 번만
    rows = list(rows.values())
    n = len(rows)
    d3 = np.array([r["r3"][OP][0] for r in rows])
    d6 = np.array([r["r6"][OP][0] for r in rows])
    g3 = np.array([r["gt_ml3"] for r in rows])
    v3 = np.array([r["r3"][OP][1] for r in rows])
    v6 = np.array([r["r6"][OP][1] for r in rows])
    sites = sorted({r["site"] for r in rows})

    def grid(key):
        combos = rows[0][key].keys()
        return {c: float(np.nanmean([r[key][c][0] for r in rows])) for c in combos}
    g3m, g6m = grid("r3"), grid("r6")
    best6 = max(g6m, key=g6m.get)
    best3 = max(g3m, key=g3m.get)
    vb6 = np.array([r["r6"][best6][1] for r in rows])

    def vol(pred):
        diff = pred - g3
        slope = float(np.polyfit(g3, pred, 1)[0])
        return dict(pearson_r=float(stats.pearsonr(pred, g3)[0]),
                    spearman=float(stats.spearmanr(pred, g3)[0]),
                    median_bias_ml=float(np.median(diff)),
                    median_ratio=float(np.median(pred / np.maximum(g3, 1e-6))),
                    slope=slope)

    out = dict(
        n=n, operating_point=OP,
        dice_3mm=dict(mean=float(np.nanmean(d3)), median=float(np.nanmedian(d3))),
        dice_6mm=dict(mean=float(np.nanmean(d6)), median=float(np.nanmedian(d6))),
        dice_drop_mean=float(np.nanmean(d6 - d3)),
        subjects_worse=int((d6 < d3).sum()),
        by_site={s: dict(d3=float(np.nanmean([r["r3"][OP][0] for r in rows if r["site"] == s])),
                         d6=float(np.nanmean([r["r6"][OP][0] for r in rows if r["site"] == s])))
                 for s in sites},
        best_threshold_3mm=dict(op=best3, mean_dice=g3m[best3]),
        best_threshold_6mm=dict(op=best6, mean_dice=g6m[best6]),
        grid_6mm={k: round(v, 4) for k, v in sorted(g6m.items(), key=lambda kv: -kv[1])},
        territory_coverage=dict(mm3=float(np.mean([r["cov3"] for r in rows])),
                                mm6=float(np.mean([r["cov6"] for r in rows]))),
        volume_vs_true_3mm_gt=dict(at_3mm=vol(v3), at_6mm=vol(v6), at_6mm_best=vol(vb6)),
        by_size={},
    )
    for lo, hi in ((0, 5), (5, 15), (15, 1e9)):
        m = (g3 >= lo) & (g3 < hi)
        out["by_size"][f"{lo}-{hi if hi < 1e8 else ''} mL"] = dict(
            n=int(m.sum()), d3=float(np.nanmean(d3[m])), d6=float(np.nanmean(d6[m])))
    # 같은 60명으로 고른 값을 같은 60명에서 재면 낙관적이다 -> 사이트 하나 떼고 고르기
    loso = {}
    for hold in sites:
        tr = [r for r in rows if r["site"] != hold]
        te = [r for r in rows if r["site"] == hold]
        m = {c: np.nanmean([r["r6"][c][0] for r in tr]) for c in rows[0]["r6"]}
        pick = max(m, key=m.get)
        loso[hold] = dict(picked=pick, held_out=float(np.nanmean([r["r6"][pick][0] for r in te])),
                          held_out_at_op=float(np.nanmean([r["r6"][OP][0] for r in te])))
    out["loso_6mm"] = loso
    out["loso_6mm_mean"] = float(np.mean([v["held_out"] for v in loso.values()]))
    out["loso_6mm_mean_at_op"] = float(np.mean([v["held_out_at_op"] for v in loso.values()]))
    dest = os.path.join(HERE, "out", "thick_slice_summary.json")
    json.dump(out, open(dest, "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "grid_6mm"}, ensure_ascii=False, indent=1))
    print("6mm 상위 6개:", list(out["grid_6mm"].items())[:6])


if __name__ == "__main__":
    main()
