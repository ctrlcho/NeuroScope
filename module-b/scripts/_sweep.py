import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from _prep import setup, prep, ROOT
from wmh.io_oasis import list_subjects
from wmh.segment import hysteresis_grow, cleanup

cfg, pri, nm = setup()
grows = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
rows = []
for sid in list_subjects(ROOT):
    s, terr, dev, _, _, _ = prep(sid, cfg, pri, nm)
    loads = []
    for g in grows:
        m = cleanup(hysteresis_grow(dev, terr, g + 1.5, g), s.voxel_mm, cfg.min_lesion_mm3)
        loads.append(100.0 * m.sum() / terr.sum())
    rows.append((sid, s.meta["age"], s.meta["cdr"], loads))
    print("%-16s %4.0f %4s | %s" % (sid, s.meta["age"], s.meta["cdr"],
                                    "  ".join("%5.2f" % x for x in loads)), flush=True)
grp = {"young": [], "cdr0": [], "cdr0.5": [], "cdr1+": []}
for sid, age, cdr, l in rows:
    k = "young" if cdr is None else ("cdr0" if cdr == 0 else ("cdr0.5" if cdr == 0.5 else "cdr1+"))
    grp[k].append(l)
print("\ngrow_t:        " + "  ".join("%5.1f" % g for g in grows))
for k, v in grp.items():
    print("%-7s n=%2d  " % (k, len(v)) + "  ".join("%5.2f" % x for x in np.median(np.array(v), 0)))
