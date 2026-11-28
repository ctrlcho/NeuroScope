"""중심 보정 규칙 비교 실험 (첫 20명): 반복별 후보 중심마다 44×60×44 상자 Dice/부피를 기록"""
import sys, numpy as np, pandas as pd, apply_oasis as A
from loc_cache import load_ras, combine, LABEL, FS
from seg_auto import box_slices, cut, unflip, lcc, BOX1, BOX2
loc = pd.read_csv(sys.argv[1]); d = pd.read_csv("oasis_merged.csv"); d = d[d.ID.isin(set(loc.ID))]
models = A.load_models(); rows = []
for sid, disc in zip(d.ID, d.disc):
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
    cmb = combine([tuple(x) for x in loc[loc.ID == sid][["atlas", "side", "x", "y", "z"]].values])
    for side in LABEL:
        flip = side == "R"; c = np.asarray(cmb[side], float); cands = [("c0", c.copy(), np.nan, np.nan, np.nan)]
        for it in range(1, 4):
            lo, sl = box_slices(I.shape, c, BOX1); p, _ = A.predict(models, cut(I, sl, flip))
            allp = unflip(p > 0, flip); m = lcc(allp)
            if m.sum() == 0: break
            idx = np.argwhere(m); bmin, bmax = lo + idx.min(0), lo + idx.max(0)
            com = lo + idx.mean(0); c = (bmin + bmax) / 2
            cands.append((f"b{it}", c.copy(), int(m.sum()), int(bmax[1] - bmin[1] + 1), int(allp.sum())))
            cands.append((f"m{it}", com.copy(), int(m.sum()), int(bmax[1] - bmin[1] + 1), int(allp.sum())))
        for name, cc, lv, ylen, allv in cands:
            _, sl2 = box_slices(I.shape, cc, BOX2); p2, _ = A.predict(models, cut(I, sl2, flip)); pr = unflip(p2 > 0, flip)
            cs = S[sl2] == LABEL[side]
            rows.append(dict(ID=sid, side=side, cand=name, lcc_vol=lv, ylen=ylen, all_vol=allv, vol=int(pr.sum()), dice=A.dice(pr, cs), fs_in=float(cs.sum() / (S == LABEL[side]).sum())))
    pd.DataFrame(rows).to_csv("refine_exp.csv", index=False)
print("done")
