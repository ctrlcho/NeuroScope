import os, ast
import numpy as np
from wmh import cache


def cached_subjects():
    d = cache.path("subj")
    return sorted(f[:-4] for f in os.listdir(d)) if os.path.isdir(d) else []


def load(sid):
    z = np.load(os.path.join(cache.path("subj"), f"{sid}.npz"), allow_pickle=True)
    shape = tuple(int(v) for v in z["shape"])
    terr = np.zeros(int(np.prod(shape)), dtype=bool); terr[z["idx"]] = True
    dev = np.zeros(int(np.prod(shape)), dtype=np.float32); dev[z["idx"]] = z["dev"]
    dvent = np.full(int(np.prod(shape)), 1e3, dtype=np.float32); dvent[z["idx"]] = z["dvent"]
    meta = {k: (float(z[k]) if z[k].dtype.kind == "f" else z[k].item())
            for k in ("age", "cdr", "mmse", "nwbv", "etiv", "sex", "is_control",
                      "wm_peak", "gm_peak")}
    meta["sid"] = sid
    return (terr.reshape(shape), dev.reshape(shape), dvent.reshape(shape),
            tuple(float(v) for v in z["voxel"]), meta)
