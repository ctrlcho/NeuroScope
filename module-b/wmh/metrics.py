"""병변 지표, Fazekas 유사 등급, 분할 평가지표."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

CONN = ndi.generate_binary_structure(3, 1)


def lesion_metrics(mask: np.ndarray, dist_vent: np.ndarray, territory: np.ndarray,
                   voxel_mm=(1, 1, 1), periventricular_mm: float = 10.0) -> dict:
    vox = float(np.prod(voxel_mm))
    total_mm3 = float(mask.sum()) * vox
    pv = mask & (dist_vent <= periventricular_mm)
    deep = mask & (dist_vent > periventricular_mm)
    lab, n = ndi.label(mask, structure=CONN)
    sizes = (ndi.sum(mask, lab, range(1, n + 1)) * vox) if n else np.array([])
    return {
        "lesion_volume_ml": total_mm3 / 1000.0,
        "pv_volume_ml": float(pv.sum()) * vox / 1000.0,
        "deep_volume_ml": float(deep.sum()) * vox / 1000.0,
        "lesion_count": int(n),
        "largest_lesion_ml": float(sizes.max() / 1000.0) if n else 0.0,
        "territory_volume_ml": float(territory.sum()) * vox / 1000.0,
        "lesion_load_pct": (100.0 * mask.sum() / territory.sum()) if territory.any() else 0.0,
    }


def grade_from_load(load_pct: float, cuts=(2.0, 6.0, 12.0)) -> int:
    """병변부하(%) 기반 4단계 유사 등급 (0 없음 / 1 경도 / 2 중등도 / 3 중증).

    주의: 진짜 Fazekas 척도는 방사선의가 FLAIR 를 눈으로 보고 매기는 시각 등급이다.
    여기에는 정답 등급이 없으므로 이것은 어디까지나 '부하 기반 대리 등급'이며,
    절대 경계값은 임의로 정한 것이다. 등급 자체보다 순위(ranking)가 의미 있다.
    """
    c1, c2, c3 = cuts
    if load_pct < c1:
        return 0
    if load_pct < c2:
        return 1
    if load_pct < c3:
        return 2
    return 3


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / s)


def precision_recall(pred: np.ndarray, gt: np.ndarray):
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return p, r


def evaluate(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, r = precision_recall(pred, gt)
    return {"dice": dice(pred, gt), "precision": p, "recall": r,
            "pred_vox": int(pred.sum()), "gt_vox": int(gt.sum())}
