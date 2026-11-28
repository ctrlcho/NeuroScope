"""2단계-나: 캐시된 위치 추정 → U-Net으로 후보 중심 선택 → 고정 상자 분할

최종 자르기: 고른 중심에 고정 44×60×44 상자 (fix). 비교용으로 추정 중심 그대로의 상자(c0)도 기록
(예측 외접상자+MSD 여백으로 자르는 방식은 첫 20명에서 Dice 0.652, 일부 0에 가깝게 무너져 버림)
FreeSurfer 라벨(S)은 주어질 때 평가에만 쓴다.
"""
import os, sys
import numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
import apply_oasis as A
from loc_cache import load_ras, combine, LABEL, FS

BOX1, BOX2 = (48, 64, 48), (44, 60, 44)
torch.set_num_threads(2)

def box_slices(shape, c, size):
    lo = np.clip(np.round(c).astype(int) - np.array(size) // 2, 0, np.array(shape) - np.array(size))
    return lo, tuple(slice(a, a + s) for a, s in zip(lo, size))

def cut(I, sl, flip):
    ci = I[sl].astype(np.float32); return ci[::-1].copy() if flip else ci

def unflip(m, flip): return m[::-1] if flip else m

def lcc(m):
    lab, n = ndi.label(m)
    if n == 0: return m
    sz = ndi.sum(m, lab, range(1, n + 1)); return lab == (np.argmax(sz) + 1)

def msd_slices(shape, bmin, bmax, flip):
    """apply_oasis.crop_side와 같은 여백 규칙 (flip이면 x 여백 좌우 교환)"""
    mlo = np.array([A.M_HI[0] if flip else A.M_LO[0], A.M_LO[1], A.M_LO[2]])
    mhi = np.array([A.M_LO[0] if flip else A.M_HI[0], A.M_HI[1], A.M_HI[2]])
    lo = np.maximum(bmin - mlo, 0); hi = np.minimum(bmax + mhi + 1, np.array(shape))
    return tuple(slice(a, b) for a, b in zip(lo, hi))

def seg_side(I, c0, side, models, S=None):
    """후보 중심 [추정, 보정1, 보정2] 중 48×64×48 상자의 가장 큰 연결 성분이 가장 큰 중심을 고름 → 그 중심에 44×60×44 상자
    (첫 20명 실험: 보정 없이 0.770, 매번 보정 0.761~0.767, 이 규칙 0.771, 크게 빗나간 1명의 좌측만 0.735→0.788로 구제)"""
    flip = side == "R"; c = np.asarray(c0, float); cands, lvs = [], []
    for it in range(3):
        lo, sl = box_slices(I.shape, c, BOX1)
        p, _ = A.predict(models, cut(I, sl, flip)); m = unflip(lcc(p > 0), flip)
        cands.append(c.copy()); lvs.append(int(m.sum()))
        if m.sum() == 0: break
        idx = np.argwhere(m); c = (lo + idx.min(0) + lo + idx.max(0)) / 2
    j = int(np.argmax(lvs)); cc = cands[j]
    out = {"pick": j, "lcc_vol": lvs[j], "shift": float(np.linalg.norm(cc - np.asarray(c0)))}
    for name, center in (("fix", cc), ("c0", np.asarray(c0))):
        if name == "c0" and j == 0: out.update({k.replace("fix_", "c0_"): v for k, v in out.items() if k.startswith("fix_")}); continue
        sl2 = box_slices(I.shape, center, BOX2)[1]
        p2, _ = A.predict(models, cut(I, sl2, flip)); pr = unflip(p2 > 0, flip)
        out[f"{name}_vol"] = int(pr.sum()); out[f"{name}_ant"] = int(unflip(p2 == 1, flip).sum())
        out[f"{name}_touch"] = int(pr[0].any() or pr[-1].any() or pr[:, 0].any() or pr[:, -1].any() or pr[:, :, 0].any() or pr[:, :, -1].any())
        if S is not None:
            cs = S[sl2] == LABEL[side]
            out[f"{name}_dice"] = A.dice(pr, cs); out[f"{name}_fs_in"] = float(cs.sum() / (S == LABEL[side]).sum())
    if S is not None:
        idx = np.argwhere(S == LABEL[side]); tb = (idx.min(0) + idx.max(0)) / 2
        out["err_loc"] = float(np.linalg.norm(np.asarray(c0) - tb)); out["err_pick"] = float(np.linalg.norm(cc - tb))
    return out, cc

def run_subject(I, loc_rows, models, S=None):
    cmb = combine(loc_rows); r = {}
    for side in LABEL:
        o, _ = seg_side(I, cmb[side], side, models, S)
        r.update({f"{k}_{side}": v for k, v in o.items()}); r[f"spread_{side}"] = cmb[f"spread_{side}"]
    return r

_M = None
def job(a):
    global _M
    torch.set_num_threads(1)
    if _M is None: _M = A.load_models()
    sid, disc, lr = a
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
    r = run_subject(I, lr, _M, S); r["ID"] = sid; return r

if __name__ == "__main__":
    d = pd.read_csv("oasis_merged.csv"); loc = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "loc_cache.csv")
    jobs = [(sid, disc, [tuple(x) for x in loc[loc.ID == sid][["atlas", "side", "x", "y", "z"]].values]) for sid, disc in zip(d.ID, d.disc) if sid in set(loc.ID)]
    from multiprocessing import Pool
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            rows.append(r)
            if len(rows) % 20 == 0 or len(rows) == len(jobs): pd.DataFrame(rows).to_csv("oasis_unet_auto2.csv", index=False); print(len(rows), flush=True)
