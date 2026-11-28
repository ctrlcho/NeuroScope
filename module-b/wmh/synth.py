"""합성 병변: 정답을 아는 데이터로 파이프라인을 실제로 채점하기 위한 장치.

왜 필요한가
-----------
OASIS-1 에는 전문가 병변 마스크가 없어서 Dice 를 계산할 대상이 없다. 그래서
건강한 젊은 대조군의 T1 에 **정답을 아는 병변을 직접 심고** 파이프라인을 돌린다.
이렇게 하면
  (1) Dice/precision/recall 채점 코드가 실제로 돌아가는지 검증하고,
  (2) 임계값을 눈대중이 아니라 정답 기준으로 고르고,
  (3) 스캐너 도메인 시프트에 대한 강건성을 정량적으로 비교
할 수 있다. 진짜 FLAIR 데이터가 들어오면 이 채점 코드는 그대로 재사용된다.

한계(반드시 명시할 것): 합성 병변은 우리가 만든 모델이므로 여기서 나온 Dice 는
'상한'에 가깝다. 실제 병변의 형태, 경계 흐림, 동반 위축을 전부 재현하지는 못한다.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .io_oasis import WM


def _blob(shape, center, radii, rng, smooth=1.2):
    """부드러운 경계의 타원체 프로파일 (중심 1.0 -> 경계 0.0)."""
    zz = [np.arange(s, dtype=np.float32) - c for s, c in zip(shape, center)]
    g = np.meshgrid(*zz, indexing="ij")
    d2 = sum((gi / max(r, 1e-3)) ** 2 for gi, r in zip(g, radii))
    prof = np.clip(1.0 - d2, 0.0, 1.0)
    return ndi.gaussian_filter(prof.astype(np.float32), smooth)


def insert_lesions(img, seg, territory, dist_vent, voxel_mm=(1, 1, 1),
                   n_periventricular=10, n_deep=14, seed=0,
                   gm_peak=None, wm_peak=None,
                   severity=(0.30, 0.80), pv_radius_mm=(3, 9), deep_radius_mm=(2, 4.5)):
    """T1 영상에 저신호 병변을 삽입하고 (영상, 정답마스크) 를 돌려준다.

    강도 변화는 "정상 백질에서 회백질 쪽으로 severity 비율만큼 내려간다"로 준다.
    -> 실제 T1 에서 WMH 가 회백질과 비슷한 밝기로 보이는 현상을 그대로 흉내낸다.
    """
    rng = np.random.default_rng(seed)
    img = img.astype(np.float32).copy()
    shape = img.shape
    vox = np.asarray(voxel_mm, dtype=np.float32)

    if wm_peak is None:
        wm_peak = float(np.median(img[territory & (seg == WM)]))
    if gm_peak is None:
        gm_peak = wm_peak * 0.62
    gap = max(wm_peak - gm_peak, 1e-3)

    # 후보 위치: 뇌실 주위(캡) 와 심부 백질(점상)
    pv_pool = np.argwhere(territory & (dist_vent > 1.0) & (dist_vent < 8.0))
    deep_pool = np.argwhere(territory & (dist_vent >= 12.0))
    if len(pv_pool) == 0 or len(deep_pool) == 0:
        raise RuntimeError("병변을 심을 후보 복셀이 없습니다")

    gt = np.zeros(shape, dtype=bool)
    total = np.zeros(shape, dtype=np.float32)
    specs = []

    def place(pool, rad_mm, elong):
        idx = pool[rng.integers(len(pool))]
        r_mm = rng.uniform(*rad_mm)
        radii = np.array([r_mm, r_mm, r_mm], dtype=np.float32)
        if elong:                      # 뇌실주위 캡은 뇌실면을 따라 길쭉하다
            radii *= np.array([rng.uniform(1.4, 2.2), rng.uniform(1.0, 1.6), 0.6])
        radii_vox = radii / vox
        sev = rng.uniform(*severity)
        prof = _blob(shape, idx, radii_vox, rng)
        return prof, sev, dict(center=idx.tolist(), radius_mm=float(r_mm), severity=float(sev))

    for _ in range(n_periventricular):
        prof, sev, spec = place(pv_pool, pv_radius_mm, True)
        total = np.maximum(total, prof * sev)
        gt |= (prof > 0.5) & territory
        specs.append(spec | {"kind": "periventricular"})
    for _ in range(n_deep):
        prof, sev, spec = place(deep_pool, deep_radius_mm, False)
        total = np.maximum(total, prof * sev)
        gt |= (prof > 0.5) & territory
        specs.append(spec | {"kind": "deep"})

    out = img - total * gap
    # 아주 약한 잡음 (완벽한 합성 영상이 주는 비현실적 이점 제거)
    out = out + rng.normal(0, 0.01 * gap, size=shape).astype(np.float32)
    return np.clip(out, 0, None), gt, specs


def bias_field(shape, rng, strength=0.25, order=2):
    """부드러운 곱셈형 바이어스 필드 (스캐너 코일 불균일 흉내)."""
    g = np.meshgrid(*[np.linspace(-1, 1, s, dtype=np.float32) for s in shape], indexing="ij")
    f = np.zeros(shape, dtype=np.float32)
    for _ in range(4):
        cx, cy, cz = rng.uniform(-1, 1, 3)
        f += rng.uniform(-1, 1) * np.exp(-((g[0] - cx) ** 2 + (g[1] - cy) ** 2 + (g[2] - cz) ** 2) / 1.2)
    f = f / (np.abs(f).max() + 1e-6)
    return (1.0 + strength * f).astype(np.float32)


def domain_shift(img, gain=1.0, bias_strength=0.0, seed=0):
    """스캐너/기관이 바뀌었을 때의 강도 분포 변화를 흉내낸다.

    전역 배율(gain) + 부드러운 바이어스 필드. 1학기 CDT 에서 다룬 '조명 불균일'과
    수학적으로 같은 형태의 왜곡이다.
    """
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32) * float(gain)
    if bias_strength > 0:
        out = out * bias_field(img.shape, rng, bias_strength)
    return out
