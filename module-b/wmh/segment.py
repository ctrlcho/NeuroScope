"""분할: hysteresis 임계화 + 3D region growing + 형태학적 정리."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

CONN = ndi.generate_binary_structure(3, 1)   # 6-이웃


def hysteresis_grow(score: np.ndarray, territory: np.ndarray,
                    seed_t: float, grow_t: float, max_t: float = np.inf) -> np.ndarray:
    """씨앗 임계 이상에서 시작해 성장 임계 이상인 이웃으로 3D 확장.

    고전적 "임계화 + region growing" 과 결과가 동일하지만, 큐를 돌리는 대신
    연결성분 라벨링으로 한 번에 푼다(수백 배 빠르다).
      grow 영역 = 성장 임계를 넘는 복셀 전체
      결과      = 그중 씨앗을 하나라도 포함하는 연결성분만
    max_t 를 넘는 복셀(T1 에서 CSF 수준으로 어두운 곳)은 후보에서 제외한다.
    """
    valid = territory & (score < max_t)
    grow = valid & (score >= grow_t)
    seed = valid & (score >= seed_t)
    if not seed.any() or not grow.any():
        return np.zeros(score.shape, dtype=bool)
    lab, n = ndi.label(grow, structure=CONN)
    if n == 0:
        return np.zeros(score.shape, dtype=bool)
    keep = np.unique(lab[seed])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def cleanup(mask: np.ndarray, voxel_mm=(1, 1, 1), min_mm3: float = 30.0) -> np.ndarray:
    """작은 연결성분 제거 (잡음 억제)."""
    if not mask.any():
        return mask
    vox = float(np.prod(voxel_mm))
    lab, n = ndi.label(mask, structure=CONN)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1)) * vox
    keep = np.where(sizes >= min_mm3)[0] + 1
    return np.isin(lab, keep)


def segment(score: np.ndarray, territory: np.ndarray, cfg, voxel_mm=(1, 1, 1)) -> np.ndarray:
    m = hysteresis_grow(score, territory, cfg.seed_t, cfg.grow_t, cfg.max_t)
    return cleanup(m, voxel_mm, cfg.min_lesion_mm3)
