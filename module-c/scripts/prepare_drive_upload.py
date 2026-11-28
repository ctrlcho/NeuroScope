"""
OASIS-2 원본(Analyze, mpr-1)을 Colab용 NIfTI로 변환해 구글 드라이브 업로드 폴더를 만든다.

실행: OASIS_ROOT=/path/to/grad_proj python scripts/prepare_drive_upload.py

결과 폴더: {OASIS_ROOT}/drive_upload/module_c/
  t1_first_visit/   각 피험자의 첫 방문 (150명)  -> 우선 업로드
  t1_followup/      나머지 방문 (223세션)        -> 드라이브 공간이 되면 업로드
  manifest.csv      처리 순서와 임상 정보
  demographics.xlsx OASIS-2 인구통계 원본

값은 0~4095 정수라 int16으로 저장하며, 파일마다 원본과 완전히 같은지 확인한다(다르면 float32로 저장).
이미 만들어진 파일은 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 진행된다.
"""
import os
import shutil

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = os.environ.get("OASIS_ROOT", os.path.expanduser("~/Desktop/KU/grad_proj"))
DEMO = os.path.join(ROOT, "sem1", "oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx")
OUT = os.path.join(ROOT, "drive_upload", "module_c")
PRIOR_RESULTS = os.path.join(ROOT, "sem2", "v2_results.csv")

TUNING_IDS = {
    "OAS2_0001_MR1", "OAS2_0002_MR1", "OAS2_0022_MR1", "OAS2_0037_MR1", "OAS2_0040_MR1",
    "OAS2_0044_MR1", "OAS2_0051_MR1", "OAS2_0064_MR1", "OAS2_0069_MR1", "OAS2_0079_MR1",
    "OAS2_0111_MR1", "OAS2_0120_MR1", "OAS2_0154_MR1", "OAS2_0160_MR1", "OAS2_0165_MR1",
}


def find_raw(mri_id):
    for part in ("OAS2_RAW_PART1", "OAS2_RAW_PART2"):
        p = os.path.join(ROOT, part, mri_id, "RAW", "mpr-1.nifti.hdr")
        if os.path.exists(p):
            return p
    return None


def convert(src, dst):
    img = nib.load(src)
    data = np.asarray(img.dataobj).squeeze()
    as_int = data.astype(np.int16)
    if np.array_equal(as_int, data):
        out, dtype = as_int, "int16"
    else:
        out, dtype = data.astype(np.float32), "float32"
    tmp = dst + ".tmp.nii.gz"
    nib.save(nib.Nifti1Image(out, img.affine), tmp)
    back = np.asarray(nib.load(tmp).dataobj)
    if not np.array_equal(back, data.astype(back.dtype)) or not np.array_equal(back.astype(np.float64), data.astype(np.float64)):
        os.remove(tmp)
        raise RuntimeError(f"verification failed for {src}")
    os.replace(tmp, dst)
    return dtype


def main():
    demo = pd.read_excel(DEMO)
    first_visit = demo.groupby("Subject ID")["Visit"].transform("min") == demo["Visit"]
    demo["first_visit"] = first_visit

    heldout_ids = set()
    if os.path.exists(PRIOR_RESULTS):
        prior = pd.read_csv(PRIOR_RESULTS)
        heldout_ids = set(prior.loc[prior["held_out"], "MRI ID"])
    demo["prior_role"] = np.where(demo["MRI ID"].isin(TUNING_IDS), "tuning",
                                  np.where(demo["MRI ID"].isin(heldout_ids), "heldout", "new"))

    # 처리 순서: 첫 방문 전체 -> 나머지 방문. 같은 그룹 안에서는 피험자/방문 순.
    demo = demo.sort_values(["first_visit", "Subject ID", "Visit"], ascending=[False, True, True]).reset_index(drop=True)
    demo["order"] = np.arange(len(demo))
    demo["folder"] = np.where(demo["first_visit"], "t1_first_visit", "t1_followup")

    for sub in ("t1_first_visit", "t1_followup"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    dtypes, missing = {}, []
    for i, row in demo.iterrows():
        src = find_raw(row["MRI ID"])
        if src is None:
            missing.append(row["MRI ID"])
            continue
        dst = os.path.join(OUT, row["folder"], f"{row['MRI ID']}.nii.gz")
        if not os.path.exists(dst):
            dtypes[row["MRI ID"]] = convert(src, dst)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(demo)} 변환", flush=True)

    keep = ["order", "MRI ID", "Subject ID", "Visit", "MR Delay", "Group", "M/F", "Age", "EDUC", "SES",
            "MMSE", "CDR", "eTIV", "nWBV", "ASF", "first_visit", "folder", "prior_role"]
    demo[keep].to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    shutil.copy(DEMO, os.path.join(OUT, "demographics.xlsx"))

    def folder_mb(sub):
        d = os.path.join(OUT, sub)
        return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6

    print("\n완료:", OUT)
    print(f"t1_first_visit: {len(os.listdir(os.path.join(OUT, 't1_first_visit')))}개, {folder_mb('t1_first_visit'):.0f} MB")
    print(f"t1_followup:    {len(os.listdir(os.path.join(OUT, 't1_followup')))}개, {folder_mb('t1_followup'):.0f} MB")
    print("이번 실행에서 float32로 저장된 파일:", [k for k, v in dtypes.items() if v != "int16"])
    print("원본을 찾지 못한 세션:", missing)


if __name__ == "__main__":
    main()
