# 모듈 B: 백질 고신호강도(WMH) 정량화

demo_14 2학기, 담당 이소영, FLAIR + T1 (WMH 챌린지 2017, OASIS-3)

## 한 줄 요약

FLAIR 에서 백질 고신호강도를 임계화 + 3D region growing 으로 찾고, 병변 부피(mL)와
OASIS-3 정상인 대비 z 를 낸다. 통합에 넘기는 대표값은 **병변 부피 `wmh.lesion_volume_ml`** 과
그 정상 대비 z (`normative.z`, 클수록 병변이 많음) 이다. 부하 %(`reference_only.lesion_load_pct`)는
분모인 백질 영역이 위축으로 줄어 값이 부풀기 때문에 결과지 참고용으로만 둔다.

## 빠른 시작 (통합용)

```bash
python3 run.py sub_FLAIR.nii.gz sub_T1w.nii.gz --age 74 --sex F --icv 1450 \
    --ventricles sub_ventricles.nii.gz --out out/sub
```

```python
from wmh.report import analyze
rep = analyze("sub_FLAIR.nii.gz", "sub_T1w.nii.gz", age=74, sex="F", icv_cm3=1450,
              ventricle_mask="sub_ventricles.nii.gz", out_dir="out/sub")
```

- `--icv`: 두개내 부피 cm3 (모듈 A 가 계산한 값). 없으면 `normative.z` 는 null
- `--ventricles`: 모듈 C 의 `{id}_ventricles.nii.gz` (T1 격자). 뇌실주위/심부 구분에만 쓰고,
  병변을 찾는 영역과 알고리즘은 그대로다. 없으면 모듈 B 자체 뇌실을 쓴다
- FLAIR 옆에 BIDS json 이 있으면 장비(`ManufacturersModelName`)와 슬라이스 간격을 읽어
  장비별 기준(`wmh/ref_o3.json`)과 두꺼운 슬라이스 문턱을 고른다
- 결과: `report.json`, `wmh_mask.nii.gz` (FLAIR 격자, 1 = 뇌실주위, 2 = 심부)

| 항목 | 내용 |
|---|---|
| `wmh.lesion_volume_ml` | 병변 부피 (대표값) |
| `wmh.pv_volume_ml`, `wmh.deep_volume_ml` | 뇌실에서 10 mm 이내 / 바깥 |
| `normative.z`, `normative.percentile` | 정상인 대비 z (log 부피), 백분위 |
| `normative.expected` | 같은 나이, 성별, 두개내 부피, 장비 정상인의 예상 부피 (mL) |
| `normative.reference`, `normative.age_in_range` | 기준표 이름, 나이가 기준표 범위 안인지 |
| `reference_only.lesion_load_pct` | 부하 % (참고용) |
| `qc.usable`, `qc.flags` | 조직분할 실패, 기준 밖 나이 등 경고 |

정상 기준표 `wmh/norm_model_o3.json`: OASIS-3 정상(CDR 0)으로
log(병변 부피 + 0.1 mL) ~ 나이 + 성별 + 두개내 부피 + 장비(TrioTim 여부) 회귀. z = (측정 − 예측) / 잔차 SD.
장비는 FLAIR json 의 `ManufacturersModelName` 으로 읽고, 기준표에 없는 장비는 Biograph 기준으로 계산하며 경고를 단다.

## 1단계: OASIS-1 (T1 전용, 예전)

T1 기반 백질 신호 이상 정량화와 합성 병변 채점(평균 Dice 0.480 ± 0.103)은 `scripts/` 에 남아 있다.

```bash
python3 scripts/prep_cache.py 40
python3 scripts/run_batch.py     # -> out/results.csv
python3 scripts/analyze.py       # -> out/analysis.json
```

### 데이터 위치

경로를 코드에 박아두지 않고 `wmh/paths.py` 가 아래 순서로 찾는다.

1. `OASIS_ROOT` 환경변수 (지정했으면 이것만 쓴다, 틀리면 바로 에러)
2. `../disc1`: 프로젝트 폴더 바로 옆 ← 현재 배치
3. `./disc1`: 프로젝트 폴더 안

`disc1` 안에 `OAS1_0001_MR1` 같은 폴더들이 **바로** 보이는 경로를 줘야 한다.
다른 곳에 두었다면:

```bash
OASIS_ROOT=/경로/disc1 python3 scripts/prep_cache.py 40
```

## 디렉토리

```
wmh/              파이프라인 패키지
  config.py         모달리티별 설정: T1/FLAIR 전환은 여기 한 곳
  io_oasis.py       OASIS 로더 + 임상 라벨 파서
  preprocess.py     조직 사전확률, 뇌실 마스크, 백질 영역, 강도 정규화, 정상 기준 지도
  segment.py        hysteresis 임계화 + 3D region growing
  metrics.py        부피, 개수, PV/deep, 유사등급, Dice/precision/recall
  synth.py          합성 병변 생성, 도메인 시프트 시뮬레이션
  pipeline.py       엔드투엔드
  prep.py           FLAIR + T1 전처리 (뇌 마스크, 조직분할, T1->FLAIR 정합, 모듈 C 뇌실 옮기기)
  report.py         통합용 analyze(): 한 사람 -> report.json
  ref_o3.json       장비별 고정 기준 (집계값)
  norm_model_o3.json 정상 기준표 (집계값)
  viz.py            그림 공통 스타일
scripts/          실행 스크립트 (전처리 캐시, 배치, 분석, 합성 평가, 그림, 뷰어 데이터)
run.py            통합용 CLI (FLAIR + T1 -> report.json)
out/              results.csv, analysis.json, figs/, viewer/
```

## 재현성

- 난수는 전부 고정. 합성 병변 시드는 피험자 ID의 CRC32를 쓴다
  (파이썬 `hash()`는 실행마다 달라져 재현이 안 된다).
- 캐시를 전부 지우고 처음부터 다시 돌려도 `out/results.csv` 가 **비트 단위로 동일**함을 확인했다.
- 중간 산출물(사전확률, 정상 기준 지도, 피험자 캐시)은 데이터 폴더를 더럽히지 않도록
  `~/mb_cache/` 에 저장된다. 지우고 다시 만들어도 된다 (`MODULEB_CACHE` 로 위치 변경).

## 의존성 / 환경 준비

```bash
python3 -m venv .venv
source .venv/bin/activate          # 터미널 새로 열 때마다 한 번
pip install -r requirements.txt
```

`numpy scipy nibabel pandas matplotlib pillow` 만 쓴다.

한글 폰트는 환경마다 다르므로 `wmh/viz.py` 가 설치된 것을 자동으로 고른다
(macOS: Apple SD Gothic Neo / 리눅스: Noto CJK 또는 나눔고딕 / 윈도우: 맑은 고딕).
하나도 없으면 경고를 찍고 그림의 한글이 깨지므로, 리눅스에서는
`apt install fonts-noto-cjk` 를 먼저 해둔다.

## FLAIR 로 전환하려면

`Config.for_modality("flair")` 한 줄. 분할, 지표, 평가 코드는 손대지 않는다.
`io_wmh.py` 를 `io_oasis.py` 와 같은 인터페이스로 추가하면 된다. 자세한 계획은 리포트 7절.

---

## 2단계: WMH 챌린지 2017 (FLAIR + 전문가 정답)

OASIS-1 만으로는 (a) FLAIR 가 없고 (b) 정답 마스크가 없어 합성 병변으로밖에
채점할 수 없었다. MICCAI 2017 WMH Segmentation Challenge 데이터는 둘 다 준다.
신청, 계정, 승인 없이 받을 수 있다 (CC-BY-NC-4.0, DOI 10.34894/AECRSD).

```bash
python3 scripts/download_wmh.py --list                        # 용량 확인
python3 scripts/download_wmh.py training additional_annotations   # 2.9 GB, 60명
python3 scripts/fetch_template.py                             # MNI 템플릿 11 MB
python3 scripts/prep_wmh.py                                   # 뇌 마스크 + 조직분할 (약 20분, 이어받기)
python3 scripts/eval_wmh.py                                   # -> out/wmh_results.csv
python3 scripts/eval_wmh.py --loso --hold Utrecht             # 스캐너 일반화 검증
```

### 결과 (학습셋 60명, 전문가 정답 기준)

| | Dice 평균 | Dice 중앙 | 정밀도 | 재현율 |
|---|---:|---:|---:|---:|
| Amsterdam (n=20) | 0.593 | | 0.585 | 0.646 |
| Singapore (n=20) | 0.630 | | 0.791 | 0.586 |
| Utrecht (n=20) | 0.664 | | 0.655 | 0.728 |
| **전체 (n=60)** | **0.629** | **0.667** | 0.677 | 0.653 |

스캐너 하나를 떼고 나머지 두 곳에서 임계값을 고른 held-out Dice: **0.614**
(Amsterdam 0.593 / Singapore 0.585 / Utrecht 0.664). 세 폴드가 모두 같은
작동점(seed 5.0 / grow 3.0~3.4)을 골랐다.

**사람의 천장**: 같은 60명을 독립적으로 그린 관찰자 두 명(o3, o4) 사이의
Dice 는 평균 0.759 / 중앙 0.785 였다. 우리 0.629 는 이 천장의 83% 수준이다.

**병변 부피 일치도**: Pearson r = 0.940, Spearman rho = 0.919
(Bland-Altman 95% 한계 -16.0 ~ +9.9 mL, 중앙 편향 -1.3 mL).
임상에서 쓰는 양은 부피이므로 Dice 보다 이쪽이 더 중요하다.

### OASIS-1 과 달라진 점

| | OASIS-1 (T1) | WMH 챌린지 (FLAIR) |
|---|---|---|
| 정규화 | 조직 앵커 (GM, WM 피크) | NAWM 기준 z (위쪽 절반 sigma) |
| 정상 기준 지도 | 사용 | 미사용 (FLAIR 는 병변 대비가 충분) |
| 뇌실 주변 깎기 | 3mm | **0mm**: FLAIR 는 CSF 가 눌려 부분용적이 어둡게 나온다 |
| 백질 영역 구멍 메움 | 미사용 | **2D 사용**: 정답 포함률 0.64 → 0.93 |
| 점수 평활 | 2.5mm | **0mm**: 같은 격자라 정합 오차가 없다 |
| 복셀 | 1mm 등방 | 면내 ~1mm / **슬라이스 3mm** → `wmh/morph.py` |

`wmh/preprocess.py` 는 `wmh.morph.is_anisotropic` 으로 두 경로를 가른다.
1mm 등방 입력에서는 기존 코드와 **완전히 동일한 결과**가 나온다 (검증: `out/results.csv` 무변화).

## 3단계: OASIS-3 (FLAIR, 임상 변수, 종단)

정답 마스크는 없지만 나이, CDR, MMSE 와 종단 촬영이 있다. 챌린지에서 검증한 방법을 그대로 적용한다.
자세한 결과와 해석은 최종 보고서 9장에 있다.

```bash
# 원본은 ~/0_repos/ku/oasis3 (BIDS). 다운로드 목록: ~/0_repos/ku/oasis3_lists/
python3 scripts/prep_oasis3.py        # T1->FLAIR 강체 정합, 뇌 마스크, 조직분할 (세션당 ~45초, 이어받기)
python3 scripts/build_ref_oasis3.py   # 장비별 고정 기준 (65세 미만, CDR 0) -> wmh/ref_o3.json
python3 scripts/run_oasis3.py         # -> out/oasis3_results.csv, out/oasis3_masks/ (--legacy: 예전 방식)
python3 scripts/fig_oasis3_qc.py      # -> out/figs/oasis3_qc.png
python3 scripts/analyze_oasis3.py     # 임상 CSV(~/0_repos/ku/oasis3_clinical) 와 합쳐 Q1-Q6
python3 scripts/build_norm_oasis3.py  # 정상 기준표 -> wmh/norm_model_o3.json (집계값만 출력)

# 두꺼운 슬라이스(5-6 mm) 대응 근거: 챌린지를 6 mm 로 두껍게 만들어 재평가
python3 scripts/thick_slice_wmh.py 0:30 && python3 scripts/thick_slice_wmh.py 30:60
python3 scripts/thick_slice_summary.py   # -> out/thick_slice_summary.json
```

| | Dice (챌린지 60명) | 부피 측정/정답 (중앙값) |
|---|---|---|
| 3 mm, 5.0/3.0 | 0.629 | 0.93 |
| 6 mm 모사, 5.0/3.0 | 0.558 | 0.79 |
| 6 mm 모사, 5.0/2.5 (OASIS-3 작동점) | 0.589 (LOSO 0.588) | 1.02 |

정규화: OASIS-3 는 `fixed_ref` (GM 피크로 나눈 뒤 장비별 젊은 정상인 기준, seed 6.0 / grow 3.5, 6 mm 는 3.0).
개인 백질 기준(예전)은 WMH–나이 ρ 0.00 → 새 방식 0.38 (장비 통제 0.43), 131명.
챌린지 60명 Dice 0.649, LOSO 0.637, 부피 r 0.95 (예전 0.629 / 0.614 / 0.94).

정상 기준표 (114명, 51~93세): 정상인 나이 vs log(부피) ρ 0.36.
자기 제외 z 평균 0.00, SD 1.03, z > 1.645 6.1%.

OASIS DUA: 원본 영상은 재배포 금지. 저장소에는 코드와 집계값 json 만 올린다.
