"""두개내 부피(ICV) 추정: OASIS eTIV와 같은 원리(아틀라스 확대 배율, Buckner 2004)

- 아틀라스: eTIV를 아는 OASIS-1 10명(정상 6, CDR 0.5 1, CDR 1 3)의 머리 영상, 해마 중심 70mm 아래(목과 어깨)는 버림
- 대상 머리에 아틀라스를 3mm에서 TRSAA(이동→강체→닮음→affine)로 정합, 유사도는 양쪽 머리 마스크 안에서만
- ICV = 아틀라스 eTIV / |affine 행렬식|, 아틀라스별 추정의 중앙값 (대상이 아틀라스 본인이면 자기 제외)
"""
import numpy as np, ants
from scipy import ndimage as ndi
from . import config
from .loc_cache import load_ras

ants.config._random_seed = 1
RES = 3
ICV_ATLAS = ["OAS1_0135_MR1", "OAS1_0165_MR1", "OAS1_0363_MR1", "OAS1_0268_MR1", "OAS1_0094_MR1",
             "OAS1_0013_MR1", "OAS1_0062_MR1", "OAS1_0184_MR1", "OAS1_0424_MR1", "OAS1_0030_MR1"]
CUT = 70
TT = "TRSAA"


def to_ants(I, res=None):
    res = res or RES
    a = ants.from_numpy(I.astype(np.float32), origin=(0., 0., 0.), spacing=(1., 1., 1.))
    return ants.resample_image(a, (res, res, res), use_voxels=False, interp_type=0)


def head_mask(I, hip_z):
    """머리(두피 포함) 마스크: 밝기 임계값 → 닫힘 연산 → 구멍 메우기, 해마 중심 z - CUT 아래는 제외"""
    m = I > 0.1 * np.percentile(I[I > 0], 99)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    m[:, :, :max(int(round(hip_z)) - CUT, 0)] = False
    return m


_ATL = None
def atlases():
    global _ATL
    if _ATL is None:
        et = config.etiv(ICV_ATLAS); _ATL = []
        for sid in ICV_ATLAS:
            d = config.fs_dir(sid)
            I = load_ras(f"{d}/orig.mgz"); S = load_ras(f"{d}/aseg.mgz")
            M = head_mask(I, np.argwhere((S == 17) | (S == 53))[:, 2].mean())
            _ATL.append((sid, to_ants(I * M), (to_ants(M.astype(np.float32)) > 0.5).astype("float32"), et[sid]))
    return _ATL


def estimate_icv(I, hip_z, exclude=None):
    """I: RAS 1mm T1 배열, hip_z: 해마 중심 z(위치 추정 단계에서 나옴) → [(아틀라스, 추정 ICV cm³)]"""
    M0 = head_mask(I, hip_z); fi = to_ants(I * M0); fm = (to_ants(M0.astype(np.float32)) > 0.5).astype("float32"); out = []
    for sid, mi, mm, etiv in atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, mask=fm, moving_mask=mm, type_of_transform=TT, random_seed=1)
        M = np.array(ants.read_transform(r["fwdtransforms"][0]).parameters[:9]).reshape(3, 3)
        out.append((sid, etiv / abs(np.linalg.det(M))))
    return out


_BRA = None
def brain_atlases():
    global _BRA
    if _BRA is None:
        from . import loc_cache as L
        et = config.etiv(ICV_ATLAS); _BRA = []
        for sid in ICV_ATLAS:
            d = config.fs_dir(sid); I = load_ras(f"{d}/orig.mgz"); S = load_ras(f"{d}/aseg.mgz")
            B = ndi.binary_dilation(S > 0, iterations=8).astype(np.float32)
            _BRA.append((sid, L.to_ants(I, RES), (L.to_ants(B, RES) > 0.5).astype("float32"), et[sid]))
    return _BRA


def estimate_icv_brain(I, exclude=None):
    """새 방식(2026-11-02 OASIS-3 49명 비교에서 FreeSurfer eTIV와 상관 0.41 → 0.88):
    아틀라스 '뇌 주변'(aseg>0을 8mm 넓힘)만 맞추고 변환은 닮음(회전, 이동, 균일 확대)만 허용.
    두피와 목 모양에 끌려가는 affine 찌그러짐이 없어짐. 해마 위치가 필요 없음 → [(아틀라스, ICV cm³)]"""
    from . import loc_cache as L
    lo = max(0, L.head_top(I) - L.CROP); fi = L.to_ants(I[:, :, lo:], RES); out = []
    for sid, mi, mm, etiv in brain_atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, moving_mask=mm, type_of_transform="Similarity", random_seed=1)
        M = np.array(ants.read_transform(r["fwdtransforms"][0]).parameters[:9]).reshape(3, 3)
        out.append((sid, etiv / abs(np.linalg.det(M))))
    return out
