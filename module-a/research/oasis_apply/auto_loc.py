"""2단계: FreeSurfer 없이 해마 위치 찾기 → 고정 상자 → U-Net

1) 대상 T1(RAS, 1mm)을 4mm로 줄여 아틀라스 3명과 affine 정합 → 아틀라스의 해마 무게중심을 대상 공간으로 옮겨 평균 (아틀라스 본인은 나머지 2명만 사용)
2) 추정 중심에 48×64×48 상자 → U-Net → 예측 해마의 무게중심으로 중심 보정
3) 보정된 중심에 고정 44×60×44 상자 → U-Net → 최종 부피
FreeSurfer 라벨은 평가(중심 오차, Dice)에만 쓰고, 위치 결정에는 쓰지 않는다.
"""
import os, sys
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
import numpy as np, pandas as pd, nibabel as nib, ants, torch
from multiprocessing import Pool
import apply_oasis as A
torch.set_num_threads(1)

FS = A.FS_ROOT
BOX1, BOX2 = (48, 64, 48), (44, 60, 44)
ATLAS = [("OAS1_0135_MR1", "disc4"), ("OAS1_0165_MR1", "disc5"), ("OAS1_0363_MR1", "disc9")]

def load_ras(path):
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)

def to_ants(I, res=4):
    a = ants.from_numpy(I.astype(np.float32), origin=(0., 0., 0.), spacing=(1., 1., 1.))
    return ants.resample_image(a, (res, res, res), use_voxels=False, interp_type=0)

_ATL = None
def atlases():
    global _ATL
    if _ATL is None:
        _ATL = []
        for sid, disc in ATLAS:
            I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
            _ATL.append((sid, to_ants(I), {k: np.argwhere(S == v).mean(0) for k, v in A.LABEL.items()}))
    return _ATL

def locate(I, exclude=None):
    fi = to_ants(I); est = {"L": [], "R": []}
    for sid, mi, cen in atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, type_of_transform="Affine", random_seed=1)
        for k in est:
            p = ants.apply_transforms_to_points(3, pd.DataFrame([cen[k]], columns=["x", "y", "z"]), r["invtransforms"], whichtoinvert=[True])
            est[k].append(p.values[0])
    return {k: np.mean(v, 0) for k, v in est.items()}

def box(I, c, size, flip):
    lo = np.clip(np.round(c).astype(int) - np.array(size) // 2, 0, np.array(I.shape) - np.array(size))
    sl = tuple(slice(a, a + s) for a, s in zip(lo, size)); ci = I[sl].astype(np.float32)
    return (ci[::-1].copy() if flip else ci), lo, sl

_M = None
def models():
    global _M
    if _M is None: _M = A.load_models()
    return _M

def segment(I, S=None, exclude=None):
    """I: RAS 1mm T1. S(선택): FreeSurfer aseg, 평가용으로만 사용"""
    est = locate(I, exclude); out = {}
    for side, lab in A.LABEL.items():
        flip = side == "R"
        ci, lo, _ = box(I, est[side], BOX1, flip); p, _ = A.predict(models(), ci)
        if (p > 0).sum() == 0: ref = est[side]
        else:
            cc = np.argwhere(p > 0).mean(0)
            if flip: cc[0] = BOX1[0] - 1 - cc[0]
            ref = lo + cc
        ci2, lo2, sl2 = box(I, ref, BOX2, flip); p2, _ = A.predict(models(), ci2)
        out[f"auto_{side}"] = int((p2 > 0).sum())
        if S is not None:
            true = np.argwhere(S == lab).mean(0)
            cs = (S[sl2] == lab); cs = cs[::-1] if flip else cs
            out[f"err_est_{side}"] = float(np.linalg.norm(est[side] - true)); out[f"err_ref_{side}"] = float(np.linalg.norm(ref - true))
            out[f"dice_auto_{side}"] = A.dice(p2 > 0, cs); out[f"fs_in_box_{side}"] = int(cs.sum()); out[f"fs_total_{side}"] = int((S == lab).sum())
    return out

def job(args):
    sid, disc = args
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
    r = segment(I, S, exclude=sid); r["ID"] = sid; return r

if __name__ == "__main__":
    d = pd.read_csv("oasis_merged.csv"); subs = list(zip(d.ID, d.disc))
    if len(sys.argv) > 1: subs = subs[: int(sys.argv[1])]
    rows = []
    with Pool(2) as p:
        for n, r in enumerate(p.imap_unordered(job, subs), 1):
            rows.append(r)
            if n % 20 == 0 or n == len(subs):
                df = pd.DataFrame(rows); df.to_csv("oasis_unet_auto.csv", index=False)
                print(f"[{n}/{len(subs)}] 중심오차 추정 {df[['err_est_L','err_est_R']].values.mean():.1f}mm → 보정 {df[['err_ref_L','err_ref_R']].values.mean():.1f}mm | Dice {df[['dice_auto_L','dice_auto_R']].values.mean():.3f}", flush=True)
