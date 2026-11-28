# 모듈 C: 뇌실 확장 추적

T1 MRI에서 측뇌실을 자동으로 찾아 뇌실 부피, 머리 크기 보정 비율, Evans Index를 측정하고, 같은 사람의 반복 촬영으로 뇌실이 커지는 속도를 추적한다.

담당: 박정환

## 폴더 구성

```
module-c/
├── module_c/                 측정 패키지 (통합 시 이 폴더를 가져다 쓴다)
│   ├── pipeline.py           process_t1(): MRI 한 장 → 결과까지 한 번에
│   ├── ventricles.py         뇌실 찾기, 측정, 신뢰도 검사
│   ├── normative.py          정상 기준 z (나이, 성별, 머리 크기 보정)
│   ├── norm_model_c.json     정상 기준표 (OASIS-3 정상인)
│   ├── validation.py         SynthSeg 비교 (검증용)
│   ├── colab_runner.py       Colab 대량 실행 (중단 후 이어서 실행)
│   ├── analysis.py           결과 요약, 임상, 종단 분석, 그래프
│   └── README.md             사용법, 출력 항목, 신뢰도 표시 설명
├── notebooks/
│   ├── colab_pipeline_v3.ipynb   Colab에서 "모두 실행"으로 설치부터 요약까지 (OASIS-2)
│   └── colab_oasis3_z.ipynb      OASIS-3 처리 + 정상 기준표 만들기
└── scripts/
    ├── prepare_drive_upload.py   OASIS-2 원본 → 드라이브 업로드용 NIfTI + manifest.csv
    └── build_norm.py             측정값 표 한 장 → 정상 기준표 json
```

사람별 측정 결과(`results/`)와 예시 영상(`examples/`)은 OASIS 이용 약관 때문에 저장소에 올리지 않는다 (`.gitignore`).

## 빠른 사용

```bash
pip install -r module_c/requirements.txt
```

```python
from module_c import process_t1

result = process_t1("subject.nii.gz", "out_dir", subject_id="S001", device="cuda", age=74, sex="F")
print(result["ventricle_volume_ml"], result["normative"]["z"], result["normative"]["percentile"], result["qc_flags"])
```

GPU가 없으면 `device="cpu"`. 머리뼈 제거가 이미 끝난 영상이면 `analyze_brain(brain_path, out_dir, subject_id)`로 측정만 할 수 있다.

## 출력 예시

`{id}_result.json`

| 항목 | 값 | 의미 |
|---|---|---|
| `ventricle_volume_ml` | 82.5 | 측뇌실 부피 (mL) |
| `ventricle_ratio_pct` | 4.64 | 뇌 마스크 대비 뇌실 비율 (머리 크기 보정) |
| `evans_index` | 0.354 | 0.3 초과면 뇌실 확장 |
| `normative.z` | | 같은 나이, 성별, 머리 크기 정상인 대비 몇 표준편차 큰지 (클수록 뇌실이 큼) |
| `normative.percentile` | | 같은 조건 정상인 중 백분위 (%) |
| `normative.expected` | | 같은 조건 정상인의 예상 뇌실 부피 (mL) |
| `normative.reference` | | 기준표 이름, 나이 범위, 정상인 수 |
| `normative.age_in_range` | | 나이가 기준표 범위 안인지 |
| `qc_flags` | `[]` | 신뢰도 경고. 있으면 `needs_review = true` |

같이 저장되는 파일: `{id}_ventricles.nii.gz` (뇌실 영역), `{id}_overlay.png` (확인용 단면)

`age`, `sex`를 안 주면 `normative.z` 등은 `null`이다.

정상 기준: 정상인(CDR 0)으로 맞춘 `log(뇌실 부피) = b0 + b1*나이 + b2*남성 + b3*log(HD-BET 뇌 마스크 부피)`, z = (log 측정값 − 예측값) / 잔차 표준편차. 기준표는 `module_c/norm_model_c.json` (계수, 표준편차, 나이 범위, 사람 수, 기준 데이터 이름).

기준표 다시 만들기: `Age, sex, CDR, ventricle_volume_ml, brain_mask_volume_ml` 열이 있는 표 한 장으로

```bash
python scripts/build_norm.py --csv table.csv --hdbet-version 2.0.1
```

## 통합 시 참고

- 입력: nibabel로 읽을 수 있는 3D T1 (NIfTI, Analyze, MGZ). DICOM은 미지원
- 머리뼈 제거는 HD-BET을 쓴다. 다른 모듈과 공통 입력 처리를 맞추면 `analyze_brain()`에 뇌 영상만 넘기면 된다.
- 모듈 B용 뇌실 마스크: `ventricle_mask(t1_path, out_dir, subject_id)` → 원본 T1과 같은 격자의 0/1 NIfTI 경로. 이미 처리한 결과가 있으면 다시 돌리지 않는다.

```python
from module_c import ventricle_mask
from wmh.report import analyze
analyze(flair, t1, age=age, sex=sex, ventricle_mask=ventricle_mask(t1, "out_c", "S001"))
```

- 머리 크기 보정은 HD-BET 뇌 마스크 부피를 쓴다 (OASIS eTIV와 r = 0.96). 모듈 A의 두개내 부피 추정과 맞출 수 있다.

## 주요 결과 (OASIS-2, MRI 310개)

- SynthSeg 대비 Dice 0.78, 부피 순위 상관 ρ = 0.99, Evans Index 평균 오차 0.012
- 한 시점 뇌실 크기의 CDR 구분력은 약함 (AUC 0.60, SynthSeg도 동일)
- 연간 뇌실 증가율: 정상 3.4% / 전환 4.1% / 치매 6.2% (p = 0.0001, 105명)

## 정상 기준과 3T 적용 (OASIS-3, 1차 176명)

- 기준표: 정상인 139명, 46.1~88.9세 (HD-BET 2.0.1, TTA)
- 자기 제외(10-fold) 정상인 z: 평균 0.00, 표준편차 1.02, z > 1.645 5.8%
- 인지저하 28명 z 평균 +0.77, 정상 대비 AUC 0.717
- FreeSurfer 측뇌실과 상관 r = 0.978 (157명), 부피 비율 중앙값 C / FreeSurfer 0.93

자세한 내용은 최종 보고서 10장에 있다.
