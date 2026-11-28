"""두개내 부피(ICV) 직접 추정: OASIS eTIV와 같은 원리(아틀라스 확대 배율, Buckner 2004)를 우리 정합으로 재현

- 아틀라스: eTIV를 아는 OASIS 10명(정상 6, CDR 0.5 1, CDR 1 3)의 머리 영상(두피, 두개골 포함, 해마 중심 70mm 아래는 버림)
- 대상 머리에 아틀라스를 3mm에서 TRSAA(이동→강체→닮음→affine)로 정합, 유사도는 양쪽 머리 마스크 안에서만 (대상도 같은 기준으로 자름)
- affine 행렬식 det = (아틀라스 공간 부피 / 대상 공간 부피) → 대상 ICV = 아틀라스 eTIV / det
- K개 추정의 중앙값. 아틀라스 본인은 자기를 뺀다.
"""
import os, sys
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
import numpy as np, pandas as pd, ants
ants.config._random_seed = 1  # registration(random_seed=)는 무시됨 → 전역 설정으로 재현성 확보
from scipy import ndimage as ndi
from multiprocessing import Pool
sys.path.insert(0, RESEARCH + "/oasis_apply")
from loc_cache import load_ras, FS

RES = 3
ICV_ATLAS = [("OAS1_0135_MR1", "disc4"), ("OAS1_0165_MR1", "disc5"), ("OAS1_0363_MR1", "disc9"), ("OAS1_0268_MR1", "disc7"),
             ("OAS1_0094_MR1", "disc3"), ("OAS1_0013_MR1", "disc1"), ("OAS1_0062_MR1", "disc2"), ("OAS1_0184_MR1", "disc5"),
             ("OAS1_0424_MR1", "disc11"), ("OAS1_0030_MR1", "disc1")]
CL = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv").set_index("ID")

def to_ants(I, res=None):
    res = res or RES  # 호출 시점의 RES (기본값을 정의 시점에 묶지 않음)
    a = ants.from_numpy(I.astype(np.float32), origin=(0., 0., 0.), spacing=(1., 1., 1.))
    return ants.resample_image(a, (res, res, res), use_voxels=False, interp_type=0)

CUT = 70  # 해마 중심 아래 70mm보다 아래(목과 어깨)는 버림, 대상과 아틀라스에 같은 해부학적 기준 적용

def head_mask(I, hip_z):
    """머리(두피 포함) 마스크, 해마 중심 z - CUT 아래는 제외"""
    m = I > 0.1 * np.percentile(I[I > 0], 99)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    m[:, :, :max(int(round(hip_z)) - CUT, 0)] = False
    return m

_ATL = None
def atlases():
    global _ATL
    if _ATL is None:
        _ATL = []
        for sid, disc in ICV_ATLAS:
            I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
            M = head_mask(I, np.argwhere((S == 17) | (S == 53))[:, 2].mean())
            _ATL.append((sid, to_ants(I * M), (to_ants(M.astype(np.float32)) > 0.5).astype("float32"), float(CL.loc[sid, "eTIV"])))
    return _ATL

TT = "TRSAA"

def estimate_icv(I, hip_z, exclude=None):
    """I: RAS 1mm T1 배열, hip_z: 해마 중심 z(위치 추정 단계에서 나옴) → [(아틀라스, 추정 ICV cm³)]"""
    M0 = head_mask(I, hip_z); fi = to_ants(I * M0); fm = (to_ants(M0.astype(np.float32)) > 0.5).astype("float32"); out = []
    for sid, mi, mm, etiv in atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, mask=fm, moving_mask=mm, type_of_transform=TT, random_seed=1)
        M = np.array(ants.read_transform(r["fwdtransforms"][0]).parameters[:9]).reshape(3, 3)
        out.append((sid, etiv / abs(np.linalg.det(M))))
    return out

LOC = pd.read_csv(RESEARCH + "/oasis_apply/loc_cache.csv")

def hip_z_from_loc(sid):
    return LOC[LOC.ID == sid].groupby("side").z.median().mean()

def job(a):
    sid, disc = a
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz")
    return [(sid, at, v) for at, v in estimate_icv(I, hip_z_from_loc(sid), exclude=sid)]

if __name__ == "__main__":
    d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv")
    subs = list(zip(d.ID, d.disc))
    if len(sys.argv) > 1: subs = subs[: int(sys.argv[1])]
    rows = []
    with Pool(2) as p:
        for n, r in enumerate(p.imap_unordered(job, subs), 1):
            rows += r
            if n % 10 == 0 or n == len(subs):
                e = pd.DataFrame(rows, columns=["ID", "atlas", "icv"]); e.to_csv("icv_est.csv", index=False)
                s = e.groupby("ID").icv.median().rename("icv_med").to_frame().join(CL[["eTIV"]])
                print(f"[{n}/{len(subs)}] r(eTIV) {np.corrcoef(s.icv_med, s.eTIV)[0,1]:.3f} | 비율 {(s.icv_med/s.eTIV).mean():.3f}±{(s.icv_med/s.eTIV).std():.3f}", flush=True)
    s.to_csv("icv_summary.csv")
