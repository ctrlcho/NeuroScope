"""2단계-가: FreeSurfer 없이 해마 위치 추정: 아틀라스 5명 정합 결과를 캐시로 저장

v0(auto_loc.py: Affine, 전체 머리, 아틀라스 3명 평균)의 문제
  - 목까지 찍힌 영상/머리가 크게 기운 영상에서 3명 모두 같은 방향으로 25~30mm 빗나감(대상 1명)
v1(여기)
  - TRSAA(이동→강체→닮음→affine 2회) + 아틀라스 쪽 뇌 마스크(aseg>0를 8mm 부풀림)로만 유사도 계산 → 목과 어깨 영향 줄임
  - 아틀라스 5명(CN 3, CDR0.5 1, CDR≥1 1), 좌표별 중앙값으로 한두 명의 실패를 버림
  - 아틀라스 본인은 자기 자신을 빼고 4명으로 추정
출력: loc_cache.csv (대상 × 아틀라스 × 좌우, 추정 좌표). FreeSurfer 라벨은 여기서 쓰지 않는다.
"""
import os, sys
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
import numpy as np, pandas as pd, nibabel as nib, ants
ants.config._random_seed = 1  # 이 ANTsPy 버전은 registration(random_seed=)를 무시함 → 전역 설정으로만 결과가 재현됨
from scipy import ndimage as ndi
from multiprocessing import Pool

FS = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"
LABEL = {"L": 17, "R": 53}
ATLAS = [("OAS1_0135_MR1", "disc4"), ("OAS1_0165_MR1", "disc5"), ("OAS1_0363_MR1", "disc9"),
         ("OAS1_0268_MR1", "disc7"), ("OAS1_0094_MR1", "disc3")]
RES = 4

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
        for sid, disc in ATLAS:
            I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
            M = ndi.binary_dilation(S > 0, iterations=8).astype(np.float32)
            mm = (to_ants(M) > 0.5).astype("float32")
            _ATL.append((sid, to_ants(I), mm, {k: np.argwhere(S == v).mean(0) for k, v in LABEL.items()}))
    return _ATL

def locate_all(I, exclude=None):
    """I: RAS 1mm 배열 → [(atlas, side, x, y, z)]"""
    fi = to_ants(I); rows = []
    for sid, mi, mm, cen in atlases():
        if sid == exclude: continue
        r = ants.registration(fixed=fi, moving=mi, moving_mask=mm, type_of_transform="TRSAA", random_seed=1)
        for k in LABEL:
            p = ants.apply_transforms_to_points(3, pd.DataFrame([cen[k]], columns=["x", "y", "z"]), r["invtransforms"], whichtoinvert=[True]).values[0]
            rows.append((sid, k, *p))
    return rows

def combine(rows):
    """아틀라스별 추정 → 좌표별 중앙값, 중앙값에서 가장 먼 아틀라스까지 거리(퍼짐)"""
    d = pd.DataFrame(rows, columns=["atlas", "side", "x", "y", "z"]); out = {}
    for k, g in d.groupby("side"):
        P = g[["x", "y", "z"]].values; med = np.median(P, 0)
        out[k] = med; out[f"spread_{k}"] = float(np.linalg.norm(P - med, axis=1).max())
    return out

def job(args):
    sid, disc = args
    I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz")
    return [(sid, *r) for r in locate_all(I, exclude=sid)]

if __name__ == "__main__":
    d = pd.read_csv("oasis_merged.csv"); subs = list(zip(d.ID, d.disc))
    if len(sys.argv) > 1: subs = subs[: int(sys.argv[1])]
    rows = []
    with Pool(2) as p:
        for n, r in enumerate(p.imap_unordered(job, subs), 1):
            rows += r
            if n % 20 == 0 or n == len(subs):
                pd.DataFrame(rows, columns=["ID", "atlas", "side", "x", "y", "z"]).to_csv("loc_cache.csv", index=False)
                print(f"[{n}/{len(subs)}]", flush=True)
