"""SUBJ_111(Analyze) 방향 확인: 축0=뒤→앞(+A), 축1=아래→위(+S)는 영상으로 확인. 축2(좌우)의 부호를 FreeSurfer orig.mgz와의 강체 정합 일치도로 결정."""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
import numpy as np, nibabel as nib, ants, glob, sys
RAW = RESEARCH + "/data/OASIS/OASIS-1/Raw"; FS = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"

def raw_path(sid):
    return glob.glob(f"{RAW}/*/{sid}/PROCESSED/MPRAGE/SUBJ_111/{sid}_mpr_n*_anon_sbj_111.img")[0]

def raw_to_ras(A, x_is_right):
    """A[a0(+A), a1(+S), a2(좌우)] → R[x(+R), y(+A), z(+S)]"""
    R = np.transpose(A, (2, 0, 1))
    return R if x_is_right else R[::-1]

def load_raw_ras(sid, x_is_right):
    A = np.asanyarray(nib.load(raw_path(sid)).dataobj)[..., 0].astype(np.float32)
    return np.ascontiguousarray(raw_to_ras(A, x_is_right))

def ai(I): return ants.from_numpy(I.astype(np.float32), origin=(0., 0., 0.), spacing=(1., 1., 1.))

if __name__ == "__main__":
    for sid, disc in [("OAS1_0001_MR1", "disc1"), ("OAS1_0003_MR1", "disc1"), ("OAS1_0015_MR1", "disc1")]:
        F = np.asanyarray(nib.as_closest_canonical(nib.load(f"{FS}/{disc}/{sid}/mri/orig.mgz")).dataobj).astype(np.float32)
        fi = ants.resample_image(ai(F), (2, 2, 2), use_voxels=False, interp_type=0)
        for flag in (True, False):
            mi = ants.resample_image(ai(load_raw_ras(sid, flag)), (2, 2, 2), use_voxels=False, interp_type=0)
            r = ants.registration(fixed=fi, moving=mi, type_of_transform="Rigid", random_seed=1)
            w = r["warpedmovout"].numpy(); f = fi.numpy(); m = (f > 10) & (w > 10)
            cc = np.corrcoef(f[m], w[m])[0, 1]
            print(sid, "x_is_right" if flag else "x_is_left ", f"corr {cc:.3f}", flush=True)
