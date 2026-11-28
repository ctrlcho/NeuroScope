"""모듈 B: 백질 신호 이상(WMH) 정량화 파이프라인.

설계 원칙: 모달리티 무관(modality-agnostic).
  - T1  : 병변이 정상 백질보다 어둡다  -> polarity = "dark"
  - FLAIR: 병변이 정상 백질보다 밝다  -> polarity = "bright"
두 경우 모두 "정상백질(NAWM) 기준 robust z-score"로 정규화한 뒤
같은 hysteresis 임계화 + 3D region growing 코드를 탄다.
"""
__version__ = "0.3.0"
