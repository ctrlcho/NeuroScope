"""affine 정합으로 해마 중심 찾기: 속도, 정확도 시험"""
import ants, numpy as np, nibabel as nib, pandas as pd, time, os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
FS = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"
d = pd.read_csv("oasis_merged.csv")
def load(sid, disc):
    img = nib.as_closest_canonical(nib.load(f"{FS}/{disc}/{sid}/mri/orig.mgz")); seg = nib.as_closest_canonical(nib.load(f"{FS}/{disc}/{sid}/mri/aseg.mgz"))
    I = np.asanyarray(img.dataobj).astype(np.float32); S = np.asanyarray(seg.dataobj)
    ai = ants.from_numpy(I, origin=(0.,0.,0.), spacing=(1.,1.,1.))
    cen = {k: np.argwhere(S == v).mean(0) for k, v in {"L": 17, "R": 53}.items()}
    return ai, cen
atlas_ids = d[d.grp == "CN"].sort_values("Age").iloc[[10, 45, 80]][["ID", "disc", "Age"]].values.tolist()
print("atlas:", atlas_ids)
atl = [load(s, dsc) for s, dsc, _ in atlas_ids]
tgt = d[~d.ID.isin([a[0] for a in atlas_ids])].sample(8, random_state=0)
for sid, disc, grp in tgt[["ID", "disc", "grp"]].values:
    fi, true = load(sid, disc); errs = {"L": [], "R": []}; t = time.time()
    fis = ants.resample_image(fi, (4, 4, 4), use_voxels=False, interp_type=0)
    for mi, cen in atl:
        mis = ants.resample_image(mi, (4, 4, 4), use_voxels=False, interp_type=0)
        r = ants.registration(fixed=fis, moving=mis, type_of_transform="Affine", random_seed=1)
        for k in ["L", "R"]:
            pt = pd.DataFrame([cen[k]], columns=["x", "y", "z"])   # atlas 점 → 대상 공간: 역변환 사용
            p = ants.apply_transforms_to_points(3, pt, r["invtransforms"], whichtoinvert=[True])
            errs[k].append(p.values[0])
    est = {k: np.mean(errs[k], 0) for k in errs}
    e = {k: np.linalg.norm(est[k] - true[k]) for k in errs}
    print(f"{sid} {grp:7s} {time.time()-t:5.1f}s  오차 L {e['L']:.1f}mm R {e['R']:.1f}mm | 아틀라스별 L {[round(float(np.linalg.norm(x-true['L'])),1) for x in errs['L']]}")
