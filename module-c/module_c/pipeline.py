"""
모듈 C 실행 파이프라인 (통합용 진입점).

    from module_c import process_t1
    result = process_t1("subject.nii.gz", "out_dir", subject_id="S001")

또는 명령줄:
    python -m module_c.pipeline --t1 subject.nii.gz --out out_dir --device cuda

입력: nibabel로 읽을 수 있는 3D T1 영상 (NIfTI .nii/.nii.gz, Analyze .hdr/.img, .mgz). DICOM은 미지원.
출력 (out_dir):
    {id}_brain.nii.gz      HD-BET 스컬스트리핑 결과
    {id}_ventricles.nii.gz 뇌실 마스크 (0/1)
    {id}_overlay.png       Evans Index 측정 단면 위 뇌실 표시
    {id}_result.json       측정값, 신뢰도 표시(qc_flags), 설정값
"""
import argparse
import json
import math
import os
import subprocess
from importlib import metadata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from . import __version__
from .normative import normative
from .ventricles import DetectParams, measure

BRAIN_SUFFIX = "_brain.nii.gz"


def to_nifti(src, dst):
    """3D NIfTI(.nii.gz)로 변환. 값이 정수면 int16으로 손실 없이 저장한다."""
    img = nib.load(src)
    data = np.asarray(img.dataobj).squeeze()
    if data.ndim != 3:
        raise ValueError(f"3D 영상이 아닙니다: {src} shape={data.shape}")
    as_int = data.astype(np.int16)
    out = as_int if np.array_equal(as_int, data) else data.astype(np.float32)
    nib.save(nib.Nifti1Image(out, img.affine), dst)
    return dst


def hdbet_version():
    try:
        return metadata.version("HD-BET")
    except metadata.PackageNotFoundError:
        return metadata.version("HD_BET")


def run_hdbet(input_path, output_path, device="cuda", tta=True):
    """
    HD-BET을 별도 프로세스로 실행한다. input/output은 파일 또는 폴더(폴더면 안의 .nii.gz 전부 처리).
    HD-BET 2.x(Colab)와 1.x(Python 3.9 로컬)의 옵션 차이를 자동으로 맞춘다.
    """
    major = int(hdbet_version().split(".")[0])
    cmd = ["hd-bet", "-i", input_path, "-o", output_path]
    if major >= 2:
        cmd += ["-device", device]
        if not tta:
            cmd += ["--disable_tta"]
    else:
        cmd += ["-device", "cpu" if device == "cpu" else "0", "-tta", "1" if tta else "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("HD-BET 실패:\n" + (r.stderr or r.stdout)[-2000:])
    return output_path


def save_overlay(brain_img, vent, axes, slice_idx, path, title):
    brain = np.asarray(brain_img.dataobj, dtype=np.float32).squeeze()
    s_axis = axes["s"]
    if slice_idx is None:
        other = tuple(a for a in range(3) if a != s_axis)
        slice_idx = int(np.argmax(vent.sum(axis=other))) if vent.any() else brain.shape[s_axis] // 2
    sl = [slice(None)] * 3
    sl[s_axis] = slice_idx
    sl = tuple(sl)
    img2d, m2d = brain[sl], vent[sl]
    # 화면 가로 = 좌우, 세로 = 앞뒤가 되도록 배치
    rem = [a for a in range(3) if a != s_axis]
    row_axis, col_axis = rem
    if rem.index(axes["lr"]) == 0:
        img2d, m2d = img2d.T, m2d.T
        row_axis, col_axis = col_axis, row_axis
    zooms = brain_img.header.get_zooms()
    aspect = float(zooms[row_axis]) / float(zooms[col_axis])  # 복셀 크기가 축마다 달라도 실제 비율로 표시
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for a, show in zip(ax, [False, True]):
        a.imshow(img2d, cmap="gray", origin="lower", aspect=aspect)
        if show:
            a.imshow(np.ma.masked_where(~m2d, m2d), cmap="autumn", alpha=0.55, origin="lower", aspect=aspect)
        a.axis("off")
    ax[0].set_title("T1 (skull-stripped)")
    ax[1].set_title("Ventricles (red)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def analyze_brain(brain_path, out_dir, subject_id, synthseg_path=None, params=None, age=None, sex=None):
    """스컬스트리핑이 끝난 뇌 영상으로 측정하고 결과 파일을 저장한다."""
    os.makedirs(out_dir, exist_ok=True)
    brain_img = nib.load(brain_path)
    m, vent, mask, axes = measure(brain_img, params)

    if synthseg_path is not None and os.path.exists(synthseg_path):
        from .validation import compare_with_synthseg
        m["validation"] = compare_with_synthseg(synthseg_path, brain_img, vent, mask, axes)

    mask_path = os.path.join(out_dir, f"{subject_id}_ventricles.nii.gz")
    nib.save(nib.Nifti1Image(vent.astype(np.uint8), brain_img.affine), mask_path)
    png_path = os.path.join(out_dir, f"{subject_id}_overlay.png")
    ei = m["evans_index"]
    title = f"{subject_id} | ventricles {m['ventricle_volume_ml']:.1f} mL | Evans {ei:.3f}" if not np.isnan(ei) \
        else f"{subject_id} | no ventricle found"
    save_overlay(brain_img, vent, axes, m["evans_slice"], png_path, title)

    result = {
        "module": "C",
        "module_version": __version__,
        "subject_id": subject_id,
        "subject": {"age": age, "sex": sex},
        **m,
        "normative": normative(m["ventricle_volume_ml"], m["brain_mask_volume_ml"], age, sex),
        "files": {"brain": os.path.basename(brain_path),
                  "ventricle_mask": os.path.basename(mask_path),
                  "overlay_png": os.path.basename(png_path)},
    }
    result = _clean(result)
    with open(os.path.join(out_dir, f"{subject_id}_result.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def process_t1(t1_path, out_dir, subject_id=None, device="cuda", tta=True, params=None, age=None, sex=None):
    """원본 T1 하나를 받아 변환 -> HD-BET -> 측정까지 수행한다."""
    os.makedirs(out_dir, exist_ok=True)
    if subject_id is None:
        base = os.path.basename(t1_path)
        for ext in (".nii.gz", ".nii", ".hdr", ".img", ".mgz"):
            if base.endswith(ext):
                base = base[: -len(ext)]
                break
        subject_id = base
    t1_nii = os.path.join(out_dir, f"{subject_id}_t1.nii.gz")
    to_nifti(t1_path, t1_nii)
    brain_path = os.path.join(out_dir, f"{subject_id}{BRAIN_SUFFIX}")
    run_hdbet(t1_nii, brain_path, device=device, tta=tta)
    return analyze_brain(brain_path, out_dir, subject_id, params=params, age=age, sex=sex)


def ventricle_mask(t1_path, out_dir, subject_id=None, device="cuda", tta=True):
    """원본 T1과 같은 격자의 뇌실 마스크(0/1 NIfTI) 경로를 돌려준다. 이미 처리한 결과가 있으면 다시 돌리지 않는다."""
    if subject_id is not None:
        path = os.path.join(out_dir, f"{subject_id}_ventricles.nii.gz")
        if os.path.exists(path):
            return path
    res = process_t1(t1_path, out_dir, subject_id, device=device, tta=tta)
    return os.path.join(out_dir, res["files"]["ventricle_mask"])


def main():
    ap = argparse.ArgumentParser(description="모듈 C: 뇌실 부피 및 Evans Index 측정")
    ap.add_argument("--t1", required=True, help="T1 영상 경로")
    ap.add_argument("--out", required=True, help="결과 저장 폴더")
    ap.add_argument("--id", default=None, help="대상자 ID (기본: 파일 이름)")
    ap.add_argument("--device", default="cuda", help="cuda / cpu / mps")
    ap.add_argument("--age", type=float, default=None, help="나이 (정상 기준 z 계산용)")
    ap.add_argument("--sex", default=None, help="M / F (정상 기준 z 계산용)")
    ap.add_argument("--no-tta", action="store_true", help="HD-BET 테스트 시 증강 끄기 (빠르지만 약간 덜 정확)")
    args = ap.parse_args()
    res = process_t1(args.t1, args.out, args.id, device=args.device, tta=not args.no_tta, age=args.age, sex=args.sex)
    print(json.dumps({k: res[k] for k in ("subject_id", "ventricle_volume_ml", "ventricle_ratio_pct",
                                          "evans_index", "normative", "qc_flags")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
