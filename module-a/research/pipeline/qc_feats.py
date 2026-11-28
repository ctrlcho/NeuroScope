"""신뢰도 경고 규칙을 정하기 위한 품질 지표 수집 (189명, FreeSurfer Dice와 함께)"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path[:0] = [RESEARCH + "/oasis_apply", RESEARCH + "/pipeline"]
import numpy as np, pandas as pd, torch
import apply_oasis as A
from loc_cache import load_ras, combine, FS, LABEL
from seg_auto import seg_side
from hippo_report import final_seg
torch.set_num_threads(1)

d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv"); loc = pd.read_csv(RESEARCH + "/oasis_apply/loc_cache.csv")
ms = A.load_models(); rows = []
for n, (sid, disc) in enumerate(zip(d.ID, d.disc), 1):
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
    cmb = combine([tuple(x) for x in loc[loc.ID == sid][["atlas", "side", "x", "y", "z"]].values])
    half = I.shape[0] // 2; xs = np.arange(I.shape[0])[:, None, None]
    for s in "LR":
        o, cc = seg_side(I, cmb[s], s, ms); M, q = final_seg(I, cc, s, ms)
        pr = (M > 0) & ((xs < half) if s == "L" else (xs >= half))
        rows.append(dict(ID=sid, side=s, spread_mm=cmb[f"spread_{s}"], shift_mm=o["shift"], dice_fs=A.dice(pr, S == LABEL[s]), **q))
    if n % 20 == 0 or n == len(d):
        pd.DataFrame(rows).to_csv(RESEARCH + "/pipeline/qc_feats.csv", index=False); print(n, flush=True)
