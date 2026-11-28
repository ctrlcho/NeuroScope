"""hippo_report 끝까지 시험: 같은 사람(OAS1_0001)을 여러 입력 형식으로 넣었을 때 결과가 같은가"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, tempfile, glob
sys.path.insert(0, RESEARCH + "/pipeline")
import numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_to_output
from hippo_report import analyze

SID = "OAS1_0001_MR1"
ROW = pd.read_excel(RESEARCH + "/data/OASIS/OASIS-1/oasis_cross-sectional-5708aa0a98d82080.xlsx").set_index("ID").loc[SID]
AGE, SEX = float(ROW["Age"]), ROW["M/F"]
SD = tempfile.mkdtemp(prefix="report_test_")
mgz = RESEARCH + f"/data/OASIS/OASIS-1/FreeSurfer/disc1/{SID}/mri/orig.mgz"
raw = glob.glob(RESEARCH + f"/data/OASIS/OASIS-1/Raw/disc1/{SID}/PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.img")[0]
img = nib.as_closest_canonical(nib.load(mgz)); A = np.asanyarray(img.dataobj).astype(np.float32)
B = np.flip(np.flip(A, 0), 1); aff = img.affine.copy()  # LPS로 저장
for ax in (0, 1): aff[:3, 3] += aff[:3, ax] * (A.shape[ax] - 1); aff[:3, ax] *= -1
nib.save(nib.Nifti1Image(np.ascontiguousarray(B), aff), f"{SD}/lps.nii.gz")
nib.save(resample_to_output(img, voxel_sizes=(1, 1, 1.25), order=1), f"{SD}/res125.nii.gz")

inputs = {"orig.mgz (기준)": mgz, "NIfTI LPS 방향": f"{SD}/lps.nii.gz", "NIfTI 1×1×1.25mm": f"{SD}/res125.nii.gz", "OASIS 원본 Analyze": raw,
          "다시 orig.mgz": mgz}
rows = []
for name, p in inputs.items():
    r = analyze(p, AGE, SEX, out_dir=f"{SD}/{name.split()[0]}", make_figure=name.startswith("orig"))
    h, n = r["hippocampus"], r["normative"]
    rows.append(dict(입력=name, 왼쪽=h["left_mm3"], 오른쪽=h["right_mm3"], ICV=r["icv"]["cm3"], z=round(n["z"], 2), 백분위=round(n["percentile"]),
                     판정=r["interpretation"], 경고=len(r["qc"]["flags"]), 초=r["runtime_s"]))
    print(rows[-1], flush=True)
t = pd.DataFrame(rows); print(t.to_string(index=False))
cols = ["왼쪽", "오른쪽", "ICV", "z"]
assert (t.iloc[4][cols] == t.iloc[0][cols]).all(), "재현성 실패"
assert (t.iloc[1][cols] == t.iloc[0][cols]).all(), "방향 불변 실패"
print("검사 통과: 따로 실행해도 결과 완전히 동일, 방향만 바꾼 입력도 완전히 동일 | 결과 폴더", SD)
