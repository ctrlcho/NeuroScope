"""임계값 스윕: 캐시된 편차 점수로 grow/seed 임계를 바꿔가며 군별 병변부하를 본다."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from _load_cache import cached_subjects, load
from wmh.segment import hysteresis_grow, cleanup
from wmh.config import Config

cfg = Config.for_modality("t1")
grows = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
rows = []
for sid in cached_subjects():
    terr, dev, dvent, vox, meta = load(sid)
    loads = []
    for g in grows:
        m = cleanup(hysteresis_grow(dev, terr, g + 1.5, g), vox, cfg.min_lesion_mm3)
        loads.append(100.0 * m.sum() / terr.sum())
    rows.append((sid, meta, loads))

def group(meta):
    if np.isnan(meta["cdr"]):
        return "young"
    return {0.0: "CDR 0", 0.5: "CDR 0.5"}.get(meta["cdr"], "CDR 1+")

print("grow_t:            " + "  ".join("%5.1f" % g for g in grows))
groups = {}
for sid, meta, l in rows:
    groups.setdefault(group(meta), []).append(l)
for k in ["young", "CDR 0", "CDR 0.5", "CDR 1+"]:
    a = np.array(groups[k])
    print("%-8s n=%2d median " % (k, len(a)) + "  ".join("%5.2f" % x for x in np.median(a, 0))
          + "   p90 " + "  ".join("%5.2f" % x for x in np.percentile(a, 90, axis=0)))
print()
# 분리도: CDR>=0.5 vs young+CDR0 의 AUC
from itertools import product
lab = np.array([0 if group(m) in ("young", "CDR 0") else 1 for _, m, _ in rows])
L = np.array([l for _, _, l in rows])
for j, g in enumerate(grows):
    pos, neg = L[lab == 1, j], L[lab == 0, j]
    auc = np.mean([(p > n) + 0.5 * (p == n) for p, n in product(pos, neg)])
    print("grow_t=%.1f  AUC(인지저하 vs 정상) = %.3f" % (g, auc))
