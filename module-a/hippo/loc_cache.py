"""해마 위치 추정: 아틀라스 5명(해마 위치를 아는 OASIS-1 뇌)을 대상 T1에 정합해 해마 중심을 옮겨 옴

- 대상 T1을 4mm로 줄여 TRSAA(이동→강체→닮음→affine 2회) 정합, 유사도는 아틀라스 뇌 마스크(aseg>0를 8mm 부풀림) 안에서만
- 아틀라스 5명(CN 3, CDR 0.5 1, CDR ≥1 1)의 추정을 좌표별 중앙값으로 합침, 대상이 아틀라스 본인이면 자기 제외
- 정합 전에 머리 꼭대기에서 170mm 아래까지만 남김(FSL robustfov와 같은 생각). 목과 어깨까지 넓게 찍힌 영상
  (OASIS-3 3T)에서 처음 정렬이 아래로 틀어져 해마 위치를 놓치던 문제 보정 (2026-11-01)
"""
import numpy as np, pandas as pd, nibabel as nib, ants
from scipy import ndimage as ndi
from . import config

ants.config._random_seed = 1
LABEL = {"L": 17, "R": 53}
ATLAS = ["OAS1_0135_MR1", "OAS1_0165_MR1", "OAS1_0363_MR1", "OAS1_0268_MR1", "OAS1_0094_MR1"]
RES = 4
CROP = 170


def load_ras(path):
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)


def to_ants(I, res=RES, interp=0):
    a = ants.from_numpy(I.astype(np.float32), origin=(0., 0., 0.), spacing=(1., 1., 1.))
    return ants.resample_image(a, (res, res, res), use_voxels=False, interp_type=interp)


_ATL = None
def atlases():
    global _ATL
    if _ATL is None:
        _ATL = []
        for sid in ATLAS:
            d = config.fs_dir(sid)
            I = load_ras(f"{d}/orig.mgz"); S = load_ras(f"{d}/aseg.mgz")
            M = ndi.binary_dilation(S > 0, iterations=8).astype(np.float32)
            mm = (to_ants(M) > 0.5).astype("float32")
            _ATL.append((sid, to_ants(I), mm, {k: np.argwhere(S == v).mean(0) for k, v in LABEL.items()}))
    return _ATL


def head_top(I):
    """머리(가장 큰 덩어리)의 맨 위 z"""
    m = ndi.binary_opening(I > np.percentile(I, 99) * 0.15, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return I.shape[2] - 1
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return int(np.where(m.any((0, 1)))[0].max())


def locate_all(I, exclude=None):
    """I: RAS 1mm 배열 → [(atlas, side, x, y, z)] (좌표는 자르기 전 I 기준)"""
    lo = max(0, head_top(I) - CROP)
    fi = to_ants(I[:, :, lo:]); rows = []
    for sid, mi, mm, cen in atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, moving_mask=mm, type_of_transform="TRSAA", random_seed=1)
        for k in LABEL:
            p = ants.apply_transforms_to_points(3, pd.DataFrame([cen[k]], columns=["x", "y", "z"]), r["invtransforms"], whichtoinvert=[True]).values[0]
            p[2] += lo
            rows.append((sid, k, *p))
    return rows


def combine(rows):
    """아틀라스별 추정 → 좌표별 중앙값, 중앙값에서 가장 먼 아틀라스까지 거리(퍼짐)"""
    d = pd.DataFrame(rows, columns=["atlas", "side", "x", "y", "z"]); out = {}
    for k, g in d.groupby("side"):
        P = g[["x", "y", "z"]].values; med = np.median(P, 0)
        out[k] = med; out[f"spread_{k}"] = float(np.linalg.norm(P - med, axis=1).max())
    return out
