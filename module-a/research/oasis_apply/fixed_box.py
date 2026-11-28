"""누수 점검: 자르는 상자 크기가 FreeSurfer 라벨 범위를 알려주는지 확인 → 해마 중심(FreeSurfer 무게중심)에 고정 크기 상자"""
import numpy as np, pandas as pd, nibabel as nib, time, sys
import apply_oasis as A
SIZE = tuple(int(s) for s in sys.argv[1].split("x"))
d = pd.read_csv("oasis_merged.csv")
models = A.load_models(); rows = []; t = time.time()
for sid, disc in zip(d.ID, d.disc):
    p = f"{A.FS_ROOT}/{disc}/{sid}/mri"
    img = nib.as_closest_canonical(nib.load(f"{p}/orig.mgz")); seg = nib.as_closest_canonical(nib.load(f"{p}/aseg.mgz"))
    I = np.asanyarray(img.dataobj); S = np.asanyarray(seg.dataobj); r = {"ID": sid}
    for side, lab in A.LABEL.items():
        c = np.round(np.argwhere(S == lab).mean(0)).astype(int)
        lo = np.maximum(c - np.array(SIZE) // 2, 0); hi = np.minimum(lo + np.array(SIZE), I.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi)); ci = I[sl].astype(np.float32); cs = S[sl] == lab
        if side == "R": ci, cs = ci[::-1].copy(), cs[::-1].copy()
        pr, _ = A.predict(models, ci)
        r[f"u_{side}"] = (pr > 0).sum(); r[f"dice_{side}"] = A.dice(pr > 0, cs)
    rows.append(r)
f = pd.DataFrame(rows).merge(d[["ID", "F", "U", "eTIV", "CDR", "grp"]], on="ID"); f["U2"] = f.u_L + f.u_R
from sklearn.metrics import roc_auc_score
print(f"box {SIZE}: {time.time()-t:.0f}s | Dice {((f.dice_L+f.dice_R)/2).mean():.3f} | r(U2,FS) {np.corrcoef(f.U2, f.F)[0,1]:.3f} | r(U2, 기존U) {np.corrcoef(f.U2, f.U)[0,1]:.3f} | 비율 U2/FS {(f.U2/f.F).mean():.3f}")
for t_, s in {"CN vs AD": f[f.grp != "CDR0.5"], "CN vs CDR0.5": f[f.grp != "CDR>=1"], "CN vs 전체": f}.items():
    y = (s.CDR > 0).astype(int)
    print(f"   {t_:12s} AUC 고정상자 {roc_auc_score(y, -(s.U2/s.eTIV)):.3f} | 맞춤상자 {roc_auc_score(y, -(s.U/s.eTIV)):.3f} | FreeSurfer {roc_auc_score(y, -(s.F/s.eTIV)):.3f}")
f.to_csv(f"oasis_unet_fixedbox_{sys.argv[1]}.csv", index=False)
