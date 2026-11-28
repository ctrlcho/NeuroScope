"""SynthSeg 결과와 비교해 모듈 C 측정값을 검증한다. 통합 실행에는 필요 없고, 검증할 때만 쓴다."""
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

from .ventricles import evans_index

LATERAL_LABELS = [4, 43]              # 좌/우 측뇌실 본체 (Evans Index용)
LATERAL_ALL_LABELS = [4, 43, 5, 44]   # 측뇌실 + 하각 (부피, Dice용)


def synthseg_on_grid(seg_path, ref_img):
    """SynthSeg 출력(1mm 등방)을 기준 영상 격자에 최근접 보간으로 맞춘다."""
    resampled = resample_from_to(nib.load(seg_path), ref_img, order=0)
    return np.asarray(resampled.dataobj).astype(np.int32)


def dice(a, b):
    denom = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / denom) if denom else float("nan")


def compare_with_synthseg(seg_path, brain_img, vent, mask, axes):
    seg = synthseg_on_grid(seg_path, brain_img)
    voxel_ml = float(np.prod(brain_img.header.get_zooms()[:3])) / 1000.0
    ss_all = np.isin(seg, LATERAL_ALL_LABELS)
    ss_lat = np.isin(seg, LATERAL_LABELS)
    ev = evans_index(ss_lat, mask, axes)
    tp = np.logical_and(vent, ss_all).sum()
    return {
        "synthseg_ventricle_ml": float(ss_all.sum() * voxel_ml),
        "synthseg_evans_index": ev["evans_index"],
        "dice_vs_synthseg": dice(vent, ss_all),
        "precision_vs_synthseg": float(tp / vent.sum()) if vent.sum() else float("nan"),
        "recall_vs_synthseg": float(tp / ss_all.sum()) if ss_all.sum() else float("nan"),
    }
