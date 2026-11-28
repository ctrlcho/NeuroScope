"""짝(같은 사람 반대쪽 해마) 하나만 아틀라스로 썼을 때 vs 남 중 가장 비슷한 한 명을 썼을 때"""
import os, json, numpy as np, pandas as pd, ants
from multiprocessing import Pool
import baseline_mas as B
d = pd.read_csv("mas_partner_k15_c40_s0.csv"); ex = d[d.tag == "excluded"].set_index("id")
def one(t):
    fi, fl = B.get(t); gt = fl.numpy().astype(int); out = {"id": t}
    for name, a in [("partner", B.partner(t)), ("best_other", int(ex.loc[t, "top_atlas"]))]:
        mi, ml = B.get(a); r = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN", random_seed=1)
        w = ants.apply_transforms(fixed=fi, moving=ml, transformlist=r["fwdtransforms"], interpolator="genericLabel").numpy().astype(int)
        out[name] = (B.dice(w, gt, 1) + B.dice(w, gt, 2)) / 2
    return out
with Pool(2) as p: res = pd.DataFrame(p.map(one, list(ex.index)))
res.to_csv("single_atlas_leak.csv", index=False)
print(res[["partner", "best_other"]].describe().round(4)); print("partner > best_other 비율:", (res.partner > res.best_other).mean().round(3))
