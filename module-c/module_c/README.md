# 모듈 C: 뇌실 확장 추적

T1 MRI 한 장에서 측뇌실을 자동으로 찾아 **뇌실 부피**, **머리 크기 보정 비율**, **Evans Index**를 측정한다.

## 사용법

```python
from module_c import process_t1
result = process_t1("subject.nii.gz", "out_dir", subject_id="S001", device="cuda")  # GPU 없으면 device="cpu"
print(result["evans_index"], result["ventricle_volume_ml"], result["qc_flags"])
```

명령줄:

```
python -m module_c.pipeline --t1 subject.nii.gz --out out_dir --device cuda
```

이미 스컬스트리핑된 뇌 영상이 있으면 `analyze_brain(brain_path, out_dir, subject_id)`로 측정만 할 수 있다.

## 처리 순서

1. 입력을 3D NIfTI로 변환 (NIfTI, Analyze, MGZ 지원. DICOM은 미지원)
2. HD-BET으로 두개골 제거
3. 뇌실 탐지 v2
   - 뇌 안 밝기 분포를 GMM으로 CSF, 회백질, 백질로 나눠 CSF 확률 계산
   - 뇌 표면에서 30 mm 이상 깊은 CSF를 씨앗으로 잡음 (중심선 30 mm 이내, 뇌저부 수조 제외)
   - 열림 연산으로 가는 연결 통로를 끊고, 표면에서 19 mm 이내로는 넓히지 않으며 연결된 CSF로 확장
   - 씨앗이 없으면 기준을 단계적으로 낮춰 재시도
4. Evans Index: 뇌실 높이 중심보다 위쪽 단면에서, 앞뿔(뇌실 앞뒤 중심보다 앞쪽)의 최대 좌우 폭 ÷ 같은 단면의 뇌 마스크 좌우 폭
5. 신뢰도 표시(qc_flags) 계산, 결과 저장

## 출력 (`{id}_result.json`)

| 항목 | 의미 |
|---|---|
| `ventricle_volume_ml` | 측뇌실 부피 (mL) |
| `brain_mask_volume_ml` | HD-BET 뇌 마스크 부피. OASIS eTIV와 r = 0.97로, 머리 크기 보정에 사용 |
| `ventricle_ratio_pct` | 뇌실 부피 ÷ 뇌 마스크 부피 × 100 (머리 크기 보정값) |
| `evans_index` | Evans Index. 0.3 초과면 뇌실 확장으로 봄 (`evans_enlarged`) |
| `lateral_asymmetry` | 좌우 측뇌실 부피 비대칭 (0 = 완전 대칭) |
| `qc_flags` | 사람이 확인해야 하는 경우 표시. 하나라도 있으면 `needs_review = true` |

`qc_flags` 종류

| 표시 | 조건 | 의미 |
|---|---|---|
| `no_ventricle_found` | 뇌실 부피 0 | 측정 실패 |
| `seed_fallback_used` | 기본 깊이에서 씨앗을 못 찾음 | 뇌실이 매우 작거나 영상이 특이함 |
| `small_ventricle` | 20 mL 미만 | 작은 뇌실은 경계 오차 비중이 커서 정확도가 낮음 |
| `evans_out_of_typical_range` | 0.18 미만 또는 0.45 초과 | 통상 범위를 벗어남 |
| `high_lr_asymmetry` | 비대칭 0.4 초과 | 한쪽만 잡혔거나 실제 비대칭 |
| `detached_parts` | 가장 큰 두 덩어리 밖의 조각이 5% 초과 | 뇌실이 아닌 영역이 섞였을 가능성 |
| `unusual_brain_mask_volume` | 뇌 마스크 850~1900 mL 밖 | 스컬스트리핑 실패 가능성 |

## 검증 요약

- 기준: SynthSeg 1.0 (공개 뇌 구조 분할 모델)의 측뇌실 라벨
- 설정값 결정: OASIS-2 15명 (로컬, HD-BET 1.1)
- held-out 검증: 설정값 결정에 쓰지 않은 22명 (Colab, HD-BET 2.0.1), 평균 Dice 0.78, 부피 순위 상관 0.99
- 대량 검증: OASIS-2 MRI 310개 (150명), 평균 Dice 0.78, 부피 순위 상관 0.99, Evans Index 평균 오차 0.012, 부피는 SynthSeg 대비 약 10% 작게 측정
- 자세한 내용: 최종 보고서 10장

## 한계

- 뇌 마스크 부피는 두개내 부피(eTIV)의 근사값이며, 위축이 심할수록 약간 작아지는 경향이 있다.
- 작은 뇌실(20 mL 미만)은 정확도가 낮다.
- OASIS 단일 기관(1.5T) 영상으로만 검증했다.
