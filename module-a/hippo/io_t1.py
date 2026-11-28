"""T1 영상 불러오기: 어떤 형식, 방향, 해상도든 → RAS 순서, 1mm 등방 배열

지원: NIfTI(.nii/.nii.gz), FreeSurfer(.mgz), DICOM 폴더, Analyze(.img/.hdr)
- 방향(재배향): 헤더의 좌표 변환(affine)을 따라 축 순서, 뒤집기를 RAS로 맞춤 (nibabel as_closest_canonical)
- 해상도(재샘플링): 1mm가 아니면 1mm로 선형 보간
- Analyze는 헤더에 좌우 정보가 없어 방향을 확신할 수 없음 → OASIS 원본이면 확인된 규칙 적용, 아니면 경고
"""
import os, tempfile
import numpy as np, nibabel as nib
from nibabel.processing import resample_to_output


def _from_dicom(folder):
    import dicom2nifti
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "t1.nii.gz")
        dicom2nifti.dicom_series_to_nifti(folder, out, reorient_nifti=False)
        img = nib.load(out); return nib.Nifti1Image(np.asanyarray(img.dataobj).copy(), img.affine)


def _oasis_analyze(path):
    """OASIS SUBJ_111 규칙(같은 사람 FreeSurfer 영상과 강체 정합으로 확인): 축0=+A, 축1=+S, 축2=+L → RAS"""
    A = np.asanyarray(nib.load(path).dataobj)
    A = A[..., 0] if A.ndim == 4 else A
    return nib.Nifti1Image(np.ascontiguousarray(np.transpose(A, (2, 0, 1))[::-1]).astype(np.float32), np.eye(4))


def load_t1(path):
    """→ (I: float32 RAS 1mm 배열, info: dict)"""
    info = {"source": os.path.basename(path.rstrip("/")), "warnings": []}
    if os.path.isdir(path):
        img = _from_dicom(path); info["format"] = "DICOM"
    elif path.endswith((".img", ".hdr")):
        if "_sbj_111" in path:
            img = _oasis_analyze(path.replace(".hdr", ".img")); info["format"] = "Analyze(OASIS 규칙)"
        else:
            img = nib.load(path); info["format"] = "Analyze"
            info["warnings"].append("Analyze 형식은 좌우 방향을 헤더로 확정할 수 없음, 좌/우 결과가 바뀌었을 수 있음")
    else:
        img = nib.load(path); info["format"] = type(img).__name__
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        if data.shape[3] != 1: raise ValueError(f"4D 영상(시점 {data.shape[3]}개)은 지원하지 않음, T1 한 장을 넣어 주세요")
        img = nib.Nifti1Image(data[..., 0], img.affine)
    elif data.ndim != 3:
        raise ValueError(f"3차원 영상이 아님: {data.shape}")
    info["orig_shape"] = tuple(int(s) for s in img.shape)
    info["orig_zooms"] = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])
    info["orig_axes"] = "".join(nib.aff2axcodes(img.affine))
    if not np.allclose(img.header.get_zooms()[:3], 1, atol=0.01):
        img = resample_to_output(nib.Nifti1Image(np.asanyarray(img.dataobj).astype(np.float32), img.affine), voxel_sizes=(1, 1, 1), order=1)
        info["resampled"] = True
    I = np.asanyarray(nib.as_closest_canonical(img).dataobj).astype(np.float32)
    if min(I.shape) < 120:
        info["warnings"].append(f"영상 범위가 작음 {I.shape}, 머리 전체가 찍힌 T1인지 확인")
    return I, info
