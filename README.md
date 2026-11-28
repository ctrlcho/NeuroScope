# 졸업 프로젝트 2학기 코드: NeuroScope (뇌 MRI 다중 지표)

T1(과 FLAIR) MRI와 나이, 성별을 넣으면 해마 위축(모듈 A), 뇌실 확장(모듈 C), 백질 고신호강도(모듈 B)를 차례로 재고, 같은 나이, 성별, 머리 크기 정상인 대비 z와 판정, 종합 점수, 결과지 그림을 낸다. 연구용 시제품이며 진단 도구가 아니다.

팀: 박정환(팀장, 모듈 C), 이소영(모듈 B), 조상현(모듈 A, 통합 프로그램)

## 폴더

| 폴더 | 내용 |
|---|---|
| `NeuroScope/` | 통합 실행(`neuroscope.py`), 결과지 그림, 데모 화면, 종합 점수, 설치 안내(`SETUP.md`) |
| `module-a/` | 해마 분할과 부피, 두개내 부피, 정상 기준표, 해마 모델 5개(`weights/`), 개발 실험 코드(`research/`) |
| `module-b/` | 백질 병변 검출과 부피, 장비별 기준, 정상 기준표, 데이터 준비와 평가 스크립트 |
| `module-c/` | 두개골 제거(HD-BET), 뇌실 검출, 부피와 Evans index, 정상 기준표, Colab 노트북 |

## 시작

설치 순서는 `NeuroScope/SETUP.md`, 명령 설명은 `NeuroScope/README.md`에 있다.

1. Python 3.11 가상환경에 세 모듈의 패키지를 설치한다.
2. `python module-b/scripts/fetch_template.py`로 표준 뇌 템플릿을 받는다.
3. OASIS-1 기준 뇌 10명을 각자 받아 `OASIS1_FS`, `OASIS1_TABLE`에 위치를 지정한다.
4. `python NeuroScope/test_neuroscope.py`가 `통과`를 내면 설치가 끝난 것이다.

## 들어 있지 않은 것

- OASIS 영상과 사람별 결과: OASIS 약관상 배포할 수 없다. 정상 기준표(json)에는 회귀 계수와 집계값만 들어 있다.
- 모듈 B 표준 뇌 템플릿(MNI152): 위 2번으로 받는다.
- 1학기 웹 앱(CDT, PDT, TMT)과 2학기 초 CDT 재학습 코드.

## 데이터 출처와 감사의 글

이 코드는 아래 공개 데이터로 만들고 검증했다. 데이터는 들어 있지 않으며, 각 데이터의 이용 조건에 따라 출처를 밝힌다.

- Data were provided by OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus, R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382.
- Data were provided by OASIS-2: Longitudinal: Principal Investigators: D. Marcus, R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382.
- Data were provided by OASIS-3: Longitudinal Multimodal Neuroimaging: Principal Investigators: T. Benzinger, D. Marcus, J. Morris; NIH P30 AG066444, P50 AG00561, P30 NS09857781, P01 AG026276, P01 AG003991, R01 AG043434, UL1 TR000448, R01 EB009352.
- MICCAI WMH Segmentation Challenge 2017 (CC BY-NC 4.0, doi:10.34894/AECRSD)
- Medical Segmentation Decathlon, Task04 Hippocampus (CC BY-SA 4.0). 모듈 A 가중치(`module-a/weights`)는 이 데이터로 학습한 모델을 OASIS-1로 추가 학습한 것이라, 출처를 밝히고 같은 조건(CC BY-SA 4.0)으로 공유한다.
- IXI Dataset, Imperial College London (CC BY-SA 3.0)

참고문헌

- Marcus DS, Wang TH, Parker J, et al. Open Access Series of Imaging Studies (OASIS): cross-sectional MRI data in young, middle aged, nondemented, and demented older adults. Journal of Cognitive Neuroscience. 2007;19(9):1498-1507.
- Marcus DS, Fotenos AF, Csernansky JG, Morris JC, Buckner RL. Open access series of imaging studies: longitudinal MRI data in nondemented and demented older adults. Journal of Cognitive Neuroscience. 2010;22(12):2677-2684.
- LaMontagne PJ, Benzinger TLS, Morris JC, et al. OASIS-3: longitudinal neuroimaging, clinical, and cognitive dataset for normal aging and Alzheimer disease. medRxiv. 2019. doi:10.1101/2019.12.13.19014902
- Kuijf HJ, Biesbroek JM, de Bresser J, et al. Standardized assessment of automatic segmentation of white matter hyperintensities and results of the WMH Segmentation Challenge. IEEE Transactions on Medical Imaging. 2019;38(11):2556-2568.
- Antonelli M, Reinke A, Bakas S, et al. The Medical Segmentation Decathlon. Nature Communications. 2022;13:4128.
- IXI Dataset. Imperial College London. https://brain-development.org/ixi-dataset/
