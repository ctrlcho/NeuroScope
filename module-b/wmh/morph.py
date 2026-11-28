"""비등방 복셀용 형태학 구조요소.

왜 필요한가
-----------
OASIS-1 은 1mm 등방 복셀이라 "3mm 닫힘"을 그냥 `iterations=3` 으로 써도 맞았다.
WMH 챌린지 FLAIR 는 면내 ~1mm, **슬라이스 3mm** 로 심하게 비등방이다.
같은 코드를 그대로 쓰면 z 축으로 9mm 를 닫아버려 병변이 위아래 슬라이스로 번진다.

여기서는 축마다 반지름을 복셀 수로 따로 환산한 타원체를 만든다.
"""
from __future__ import annotations

import numpy as np


def _radii(radius_mm: float, zooms, min_vox=0):
    return [max(min_vox, int(round(radius_mm / float(z)))) for z in zooms]


def ball(radius_mm: float, zooms=(1, 1, 1)) -> np.ndarray:
    """물리 반지름이 축마다 같은 타원체(= 실제 공간에서는 구)."""
    r = _radii(radius_mm, zooms, min_vox=0)
    if all(k == 0 for k in r):
        r = [1 if z == min(zooms) else 0 for z in zooms]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    d = np.zeros([2 * k + 1 for k in r], dtype=float)
    for gi, k in zip(g, r):
        d = d + (gi / k) ** 2 if k > 0 else d + (gi * 0.0)
    return d <= 1.0 + 1e-9


def disk(radius_mm: float, zooms=(1, 1, 1)) -> np.ndarray:
    """면내(축 0,1)에만 작용하는 원판. 슬라이스가 두꺼울 때 z 로 새는 것을 막는다."""
    r = _radii(radius_mm, zooms[:2], min_vox=1)
    y, x = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1]
    return (((y / r[0]) ** 2 + (x / r[1]) ** 2) <= 1.0 + 1e-9)[:, :, None]


def is_anisotropic(zooms, ratio: float = 1.5) -> bool:
    z = [float(v) for v in zooms]
    return max(z) / min(z) > ratio
