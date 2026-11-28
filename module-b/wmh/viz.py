"""그림 공통 스타일: 검증된 팔레트를 그대로 쓴다."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
LESION = "#e34948"
TERRITORY = "#2a78d6"


_KO_CANDIDATES = [
    "Apple SD Gothic Neo", "AppleGothic",          # macOS
    "Noto Sans CJK KR", "Noto Sans CJK JP",        # 리눅스 (Noto CJK)
    "NanumGothic", "NanumBarunGothic",             # 나눔 계열
    "Malgun Gothic",                               # 윈도우
]


def _korean_font_stack():
    """설치되어 있는 한글 폰트만 골라 앞에 세운다.

    환경마다 있는 폰트가 달라서(맥은 Apple SD Gothic Neo, 리눅스는 Noto CJK)
    하나만 박아두면 다른 환경에서 한글이 □□□ 로 나온다.
    """
    import matplotlib.font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    stack = [n for n in _KO_CANDIDATES if n in have]
    if not stack:
        print("[viz] 경고: 한글 폰트를 찾지 못했습니다. 그림의 한글이 깨질 수 있습니다.\n"
              "      macOS 는 기본 폰트가 있어야 정상이며, 리눅스라면 "
              "`apt install fonts-noto-cjk` 또는 나눔고딕을 설치하세요.")
    return stack + ["DejaVu Sans", "sans-serif"]


def apply_style():
    rcParams.update({
        # 한글 폰트: macOS / 리눅스 / 윈도우 후보를 모두 나열한다.
        # 설치된 것이 하나라도 있으면 matplotlib 이 그걸 고른다.
        "font.family": _korean_font_stack(),
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "figure.dpi": 120,
    })


def brain(ax, sl, vmin=0, vmax=1700):
    import numpy as np
    ax.imshow(np.rot90(sl), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def overlay(ax, mask2d, color, alpha=0.65):
    import numpy as np
    from matplotlib.colors import to_rgb
    m = np.rot90(mask2d)
    rgba = np.zeros(m.shape + (4,))
    rgba[m] = list(to_rgb(color)) + [alpha]
    ax.imshow(rgba, interpolation="nearest")
