"""T1 영상 불러오기: 어떤 형식, 방향, 해상도든 → RAS 순서, 1mm 등방 배열

지원: NIfTI(.nii/.nii.gz), FreeSurfer(.mgz), DICOM 폴더, Analyze(.img/.hdr)
- 방향: 헤더의 좌표 변환(affine)을 따라 축 순서, 뒤집기를 RAS로 맞춤 (nibabel as_closest_canonical)
- 해상도: 1mm가 아니면 1mm로 선형 보간
- Analyze는 헤더에 좌우 정보가 없어 방향을 확신할 수 없음 → OASIS 원본이면 확인된 규칙 적용, 아니면 경고
"""
import os, tempfile
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, nibabel as nib
from nibabel.processing import resample_to_output

def _from_dicom(folder):
    import dicom2nifti
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "t1.nii.gz")
        dicom2nifti.dicom_series_to_nifti(folder, out, reorient_nifti=False)
        img = nib.load(out); return nib.Nifti1Image(np.asanyarray(img.dataobj).copy(), img.affine)

def _oasis_analyze(path):
    """OASIS SUBJ_111 규칙(raw_orient.py로 확인): 축0=+A, 축1=+S, 축2=+L → RAS"""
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

def demo():
    """같은 영상을 방향, 해상도, 형식만 바꿔 저장 → 다시 읽었을 때 원본과 같은 배열이 나오는지"""
    sd = tempfile.mkdtemp(prefix="io_t1_demo_")
    src = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer/disc1/OAS1_0001_MR1/mri/orig.mgz"
    ref, _ = load_t1(src)
    img = nib.as_closest_canonical(nib.load(src)); A = np.asanyarray(img.dataobj).astype(np.float32)
    # 1) 축 순서, 뒤집기를 바꿔 저장 (affine은 그에 맞게) → 읽으면 원본과 완전히 같아야 함
    for perm, flips in [((0, 1, 2), (0, 1)), ((1, 2, 0), (0, 1, 2)), ((2, 1, 0), ())]:
        B = np.transpose(A, perm); aff = img.affine[:, list(perm) + [3]].copy()
        for ax in flips:
            B = np.flip(B, ax); aff[:3, 3] += aff[:3, ax] * (B.shape[ax] - 1); aff[:3, ax] *= -1
        name = "".join(nib.aff2axcodes(aff)); p = f"{sd}/t1_{name}.nii.gz"
        nib.save(nib.Nifti1Image(np.ascontiguousarray(B), aff), p)
        I, info = load_t1(p)
        assert info["orig_axes"] == name and I.shape == ref.shape and np.array_equal(I, ref), name
    # 2) 1×1×1.25mm(OASIS 원본 촬영 두께)로 저장 → 1mm로 돌아오면 거의 같아야 함
    p = f"{sd}/t1_1x1x1.25.nii.gz"; nib.save(resample_to_output(img, voxel_sizes=(1, 1, 1.25), order=1), p)
    I, info = load_t1(p); s = tuple(min(a, b) for a, b in zip(I.shape, ref.shape))
    c_res = np.corrcoef(I[:s[0], :s[1], :s[2]].ravel(), ref[:s[0], :s[1], :s[2]].ravel())[0, 1]
    assert info.get("resampled") and c_res > 0.97, c_res
    # 3) DICOM 폴더: 축상 슬라이스 시리즈를 만들어 다시 읽기 (DICOM 좌표는 LPS)
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid, MRImageStorage
    dd = f"{sd}/dicom"; os.makedirs(dd); series, study, frame = generate_uid(), generate_uid(), generate_uid()
    V = np.clip(A, 0, 4095).astype(np.uint16)  # V[x(+R), y(+A), z(+S)]
    for k in range(V.shape[2]):
        meta = FileMetaDataset(); meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset(); ds.file_meta = meta; ds.SOPClassUID = MRImageStorage; ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "MR"; ds.StudyInstanceUID = study; ds.SeriesInstanceUID = series; ds.FrameOfReferenceUID = frame
        ds.PatientID = "TEST"; ds.SeriesNumber = 1; ds.InstanceNumber = k + 1; ds.ImageType = ["ORIGINAL", "PRIMARY"]
        sl = V[::-1, ::-1, k].T  # 행 증가 = +P(뒤), 열 증가 = +L(왼쪽)
        ds.Rows, ds.Columns = sl.shape; ds.PixelSpacing = [1, 1]; ds.SliceThickness = 1; ds.SpacingBetweenSlices = 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]; ds.ImagePositionPatient = [0.0, 0.0, float(k)]
        ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"; ds.BitsAllocated = 16; ds.BitsStored = 12
        ds.HighBit = 11; ds.PixelRepresentation = 0; ds.PixelData = np.ascontiguousarray(sl).tobytes()
        ds.save_as(f"{dd}/{k:04d}.dcm", enforce_file_format=True)
    I, info = load_t1(dd)
    assert I.shape == ref.shape and np.array_equal(I, np.clip(ref, 0, 4095)), (I.shape, ref.shape)
    print(f"io_t1 demo 통과: 방향 3종 원본과 동일, 1×1×1.25mm 재표본 상관 {c_res:.3f}, DICOM 왕복 원본과 동일")

if __name__ == "__main__":
    demo()
