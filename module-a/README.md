# 모듈 A: 해마 위축

T1 MRI에서 좌우 해마를 자동으로 찾아 부피를 재고, 영상에서 직접 잰 머리 크기(두개내 부피), 나이, 성별로 보정해 같은 조건 정상인 대비 백분위와 위축 판정을 낸다. 결과를 믿기 어려우면 신뢰도 경고를 붙인다.

담당: 조상현

## 폴더 구성

```
module-a/
├── hippo/                    측정 패키지 (통합 시 이 폴더를 가져다 쓴다)
│   ├── hippo_report.py       analyze(): MRI 한 장 → 결과까지 한 번에
│   ├── io_t1.py              입력 읽기 (NIfTI, MGZ, Analyze, DICOM 폴더 → RAS 방향, 1mm 해상도)
│   ├── loc_cache.py          해마 위치 추정 (기준 뇌 5명 정합)
│   ├── seg_auto.py           해마 상자 고르기 + U-Net 분할
│   ├── apply_oasis.py        U-Net 불러오기, 예측
│   ├── icv_est.py            두개내 부피 추정 (기준 뇌 10명 확대 배율, 뇌 주변 닮음 정합)
│   ├── config.py             데이터, 가중치 경로 (환경변수로 변경 가능)
│   ├── norm_model_o3.json    정상 기준표 (OASIS-3 정상 3T, 회귀 계수)
│   ├── norm_model_final.json 이전 기준표 (OASIS-1, 옛 두개내 부피 방식용, 쓰지 않음)
│   └── qc_rules.json         신뢰도 경고 기준
├── weights/                  U-Net 가중치 5개 (MSD 학습 → OASIS 노인 영상으로 추가 학습)
├── research/                 학습, 평가, 그림 스크립트 (기록용. 데이터는 `research/data` 아래에 두는 구조지만 OASIS 약관과 용량 때문에 데이터와 중간 결과 표는 넣지 않아 그대로는 안 돌아감)
│   └── results/              요약 수치 (집계값만)
├── selftest.py               설치 확인
└── requirements.txt
```

## 빠른 사용

```bash
pip install -r requirements.txt
```

```python
import sys; sys.path.insert(0, "module-a")
from hippo import analyze

rep = analyze("subject.nii.gz", age=74, sex="F", out_dir="out_dir", scanner="TrioTim")  # scanner는 모르면 생략
print(rep["hippocampus"]["total_mm3"], rep["normative"]["percentile"], rep["interpretation"], rep["qc"]["usable"], rep["qc"]["flags"])
```

명령줄: `cd module-a && python -m hippo.hippo_report subject.nii.gz 74 F out_dir TrioTim` (마지막 장비 이름은 생략 가능)

GPU는 필요 없다 (CPU 1인당 1.5~3분). 나이와 성별을 빼면 부피만 나오고 정상 대비 판정은 하지 않는다. `scanner`에는 DICOM/BIDS의 장비 모델 이름(`ManufacturersModelName`)을 넣는다. 이름에 "Trio"가 들어가면 기준표의 TrioTim 항을 쓰고, 그 밖이나 모르면(생략) TrioTim이 아닌 것으로 계산한다. `return_mask=True`를 주면 해마 영역 배열도 함께 돌려준다.

### 데이터 준비 (필수)

해마 위치와 머리 크기를 재는 데 OASIS-1 사람 10명의 영상을 기준 뇌(아틀라스)로 쓴다. **OASIS 약관상 팀원끼리도 데이터를 나눌 수 없으므로** 각자 [oasis-brains.org](https://www.oasis-brains.org)에서 OASIS-1을 받아 아래처럼 둔다.

| 필요한 것 | 넣는 곳 |
|---|---|
| FreeSurfer 폴더 10명 (`mri/orig.mgz`, `mri/aseg.mgz`): OAS1_0013, 0030 (disc1), 0062 (disc2), 0094 (disc3), 0135 (disc4), 0165, 0184 (disc5), 0268 (disc7), 0363 (disc9), 0424 (disc11) | `module-a/oasis_data/FreeSurfer/` (disc 폴더째 또는 사람 폴더만) |
| 임상표 (기준 뇌 10명의 eTIV): `oasis_cross-sectional.csv`로 두거나, 받은 `.xlsx`는 `OASIS1_TABLE`로 경로를 준다 | `module-a/oasis_data/` |

다른 곳에 두었으면 환경변수 `OASIS1_FS`, `OASIS1_TABLE`로 경로를 준다. `oasis_data/`는 gitignore되어 있다. **OASIS 영상과 사람별 결과표는 저장소에 올리지 않는다.**

설치 확인: `python selftest.py` (disc1의 OAS1_0001로 한 번 돌려 결과가 정상 범위인지 확인, 약 3분)

## 출력 예시

OASIS-1 정상 74세 여성 1명

| 항목 | 값 | 의미 |
|---|---|---|
| `hippocampus.left_mm3` / `right_mm3` | 3,607 / 3,800 | 해마 부피 (mm³) |
| `hippocampus.total_mm3` | 7,407 | 좌+우 |
| `hippocampus.asymmetry_pct` | -5.2 | 좌우 비대칭 (%), 정상 95% 범위(-16.5 ~ +8.6) 밖이면 `asymmetry_unusual = true` |
| `icv.cm3` | 1,314.6 | 두개내 부피 = 머리 크기 (cm³) |
| `normative.percentile` | 76 | 같은 나이, 성별, 머리 크기 정상인 중 백분위 (%) |
| `normative.z` | +0.71 | 정상 평균에서 몇 표준편차 떨어졌는지 |
| `normative.scanner` / `scanner_trio` | `null` / `false` | 받은 장비 이름, 기준표의 TrioTim 항을 썼는지 |
| `normative.near_cutoff` | `false` | z가 판정 경계(-1, -1.645)에서 ±0.43 안이면 `true`, 같은 날 다시 찍어도 판정이 바뀔 수 있음 |
| `interpretation` | 정상 범위 | z ≥ -1 정상 범위 / -1.645 ≤ z < -1 경계(하위 16%) / z < -1.645 위축 의심(하위 5%) / 분할 실패면 "결과 사용 불가" |
| `qc.usable` | `true` | `false`면 분할 실패 의심 → 부피, z를 쓰지 않는다 |
| `qc.flags` | `[]` | 신뢰도 경고. 있으면 `qc.ok = false` → 그림으로 직접 확인 |
| `qc.notes` | `[]` | 참고 문구 (판정에 영향 없음) |

같이 저장되는 파일: `report.json` (전체 결과), `overlay.png` (좌우 해마 관상면, 시상면 + 정상 기준 그래프)

그 밖의 항목: 해마 머리, 몸통 부피(`*_head_mm3`, `*_body_tail_mm3`), 좌우 각각의 z, 백분위(`z_left/right`, `percentile_left/right`), 같은 조건 정상인의 예상 부피(`expected_mm3`), 기준표 나이 범위 안인지(`age_in_range`), 두개내 부피 추정 퍼짐(`icv.spread_pct`), 경고 판단에 쓴 숫자(`qc.metrics`), 입력 형식, 방향, 해상도(`input`), 처리 시간(`runtime_s`).

## 처리 방법

1. **입력 맞추기**: 파일 헤더를 보고 축 방향을 RAS로 맞추고(재배향), 1mm가 아니면 1mm로 선형 보간한다(재샘플링).
2. **해마 위치 찾기**: 해마 위치를 아는 기준 뇌 5명을 대상 영상에 정합(이동 → 회전 → 확대, 축소 → affine)해 해마 중심을 옮겨 오고, 5개 추정의 중앙값을 쓴다.
3. **해마 분할**: 추정 중심 주변 후보 3곳 중 U-Net이 해마를 가장 크게 잡은 곳에 44×60×44 상자를 놓고, U-Net 5개의 평균으로 해마를 칠한다. 오른쪽 해마는 좌우를 뒤집어 넣는다.
4. **두개내 부피**: 머리 크기를 아는 기준 뇌 10명을 대상 영상에 겹쳐 얼마나 늘렸는지(닮음 정합 = 이동, 회전, 같은 비율 확대, 행렬식)로 계산하고 10개 값의 중앙값을 쓴다. 기준 뇌 쪽은 뇌와 그 주변(FreeSurfer 뇌 영역을 8mm 넓힌 범위)만 맞추고, 대상 쪽은 머리 꼭대기에서 170mm 아래까지만 쓴다. 해마 위치가 필요 없어 1명당 CPU 1개로 약 25초.
5. **정상 기준표** (`norm_model_o3.json`): OASIS-3 정상인(CDR 0) 3T 영상 42~93세 678명으로 만든 `해마 부피 = 나이 + 성별 + 두개내 부피 + TrioTim 여부` 회귀식으로 z와 백분위를 낸다 (합계: 7850 - 46.1×나이 + 91×남성 + 1.92×두개내 부피 - 244×TrioTim, 표준편차 683 mm³). TrioTim 항은 v0.3.2(2026-11-11)부터: 항이 없으면 TrioTim 정상인 z 평균이 -0.24, Biograph +0.11로 치우쳤다(FreeSurfer에서는 이 차이가 작아 A 측정이 장비 영상 차이를 타는 것으로 봄). 항을 넣으면 Biograph +0.05, TrioTim 0.00, 장비 기록 없음 -0.05가 되고 AUC는 0.789 → 0.794로 거의 같다. 장비 기록 없음은 TrioTim 아님으로 넣었다(319세션 중 275세션이 Biograph와 같은 촬영 설정). OASIS-3 밖의 장비에는 이 항이 맞지 않으므로 그 장비 정상인 약 20명으로 z 치우침을 재서 빼는 단계가 필요하다(IXI 확인, 아직 코드에는 없음).
6. **신뢰도 경고** (`qc_rules.json`):
   - 분할 실패 → `qc.usable = false`, 결과 사용 불가: 모델 5개 일치도 < 0.70, 분할 조각남(가장 큰 덩어리 < 95%)
   - 경고 → `qc.ok = false`: 두개내 부피 추정의 기준 뇌 간 차이(사분위 범위) > 25%, 나이가 기준표 범위 밖
   - 참고(`qc.notes`, 판정에 영향 없음): 위치 보정 > 8mm, 기준 뇌 간 위치 퍼짐 > 30mm, 상자 경계 접촉, OASIS-3에서 실제 부피 오차와 관계가 없었다
   - 참고: 판정 경계 근처(z가 -1 또는 -1.645에서 ±0.43 안, `qc_rules.json`의 `retest_z_95`), 같은 날 재촬영 91쌍에서 판정이 바뀐 5명을 모두 잡았고, OASIS-3 815명 중 28%에 붙는다. 결과지 그림의 판정 줄에도 표시된다
7. **U-Net 학습**: MSD Task04 해마 데이터(젊은 성인 260개)로 3D U-Net을 학습한 뒤, OASIS-1 60세 이상 189명의 FreeSurfer 해마 라벨로 추가 학습했다. 사람 단위 5-fold로 나눠 각 사람은 자기를 학습에 쓰지 않은 모델로만 평가했다.

같은 입력은 다시 돌려도 결과가 같다(정합 난수 고정). 이를 위해 `hippo`를 import하면 ANTs 스레드가 1개로 고정되므로, **`ants`보다 `hippo`를 먼저 import**한다.

## 통합 시 참고

- 입력: NIfTI, MGZ, Analyze, DICOM 폴더. 방향, 해상도가 달라도 알아서 맞춘다. 현재는 파일 경로를 받는다.
- 머리뼈 제거는 쓰지 않는다(정합 기반). 공통 입력 처리를 맞출 때 `hippo.io_t1.load_t1()`(RAS 1mm 배열 반환)을 다른 모듈과 공유할 수 있다.
- 머리 크기 보정: 모듈 A는 기준 뇌 확대 배율로 두개내 부피를 추정한다(OASIS-3 815명에서 FreeSurfer eTIV와 r = 0.89). 모듈 C의 HD-BET 뇌 마스크 부피(r = 0.96)는 병이 진행되면 같이 줄어드는 값이라 보정에는 두개내 부피를 쓴다 (OASIS-3에서 FreeSurfer 뇌 부피로 보정하면 AUC 0.781, 두개내 부피 0.789).
- 다른 모듈이 해마 위에 더하는 정보 (OASIS-3, FreeSurfer 값으로 대신 확인, 나이+성별+해마 z 모델 기준): 백질 병변(T1 저신호), 측뇌실은 정상 vs 인지저하, 치매, 심한 정도, MMSE, 5년 안 전환 어디서도 더하는 것이 없었다. 전체 뇌 위축(뇌 부피 ÷ 두개내 부피)만 조금 더했는데(정상 vs 인지저하 AUC 0.816 → 0.827), FreeSurfer eTIV로 나눌 때만 그렇고 모듈 A 두개내 부피(오차 표준편차 약 6%)로 나누면 이득이 사라진다.
- 해마 영역은 `analyze(..., return_mask=True)`로 받는다 (RAS 1mm 배열, 0 배경 / 1 해마 머리 / 2 몸통과 꼬리).
- 기준 뇌가 OASIS-1 영상이므로, 외부 공개 버전을 만들려면 공개 아틀라스로 바꿔야 한다.

## 주요 결과 (OASIS-1 60세 이상 198명, 사람 단위 교차검증)

- FreeSurfer 대비 Dice 0.855 (추가 학습 전 0.778), 치매군(CDR ≥1) 0.739 → 0.832, 부피 상관 r = 0.965
- 정상 vs 치매(CDR ≥1) AUC 0.868 (해마/두개내 부피), 결과지 백분위 기준 0.855. FreeSurfer 결과가 있는 같은 189명에서 0.864 vs FreeSurfer 0.849로 같은 수준 (차이 유의하지 않음)
- 정상 vs CDR 0.5 AUC 0.772, 정상 vs 전체 0.801
- 정상 기준표: 정상인 중 하위 5% 미만이 4% (기대 5%), CDR ≥1의 50%, CDR 0.5의 39%가 하위 5% 미만
- 두개내 부피 추정: OASIS eTIV와 r = 0.884, 치매 그룹 쪽 치우침 없음

위 결과는 옛 두개내 부피 방식과 OASIS-1 기준표 기준이다. 새 두개내 부피 방식은 OASIS-1 31명에서 eTIV와 r = 0.91, 차이 중앙값 2.0% (최대 8.1%, 기준 뇌 10명은 자기 자신을 빼고 계산). 새 OASIS-3 기준표를 OASIS-1(1.5T) 정상 10명에 쓰면 z 평균 +0.15로 큰 치우침은 보이지 않지만 사람 수가 적어 확정은 못 한다.

## 다른 데이터에서 확인 (OASIS-3 3T 818명, 2026-11)

학습에 쓰지 않은 OASIS-3(다른 장비, 3T)에서 사람마다 영상 1장씩.

- 분할 실패 3명(0.4%)은 실패 경고가 모두 잡았다. 나머지 815명에서 FreeSurfer 해마 합 부피와 r = 0.945 (왼쪽 0.925, 오른쪽 0.932)
- 두개내 부피: 새 방식으로 FreeSurfer eTIV와 r = 0.89 (옛 방식 0.63), 20% 넘게 틀린 사람 1.8% (옛 방식 17%)
- 정상(CDR 0) vs CDR ≥ 0.5 AUC (OASIS-3 정상 기준표, 자기 자신 빼고 만든 기준표로 계산):

  | 방식 | AUC (95% 범위) |
  |---|---|
  | 모듈 A, 새 두개내 부피, 좌+우 합 (결과지 판정) | 0.789 (0.743~0.830) |
  | 모듈 A, 새 두개내 부피, 작은 쪽 | 0.802 (0.757~0.843) |
  | 모듈 A, 옛 두개내 부피, 좌+우 합 | 0.780 (0.735~0.822) |
  | FreeSurfer 해마 + FreeSurfer eTIV, 좌+우 합 | 0.805 (0.763~0.845) |

  작은 쪽 기준은 FreeSurfer와 차이가 없지만(-0.003, 95% 범위 -0.024~0.018), 정상인 5%만 위축으로 잘못 보게 선을 맞추면 잡아내는 비율이 합 기준과 같아(둘 다 35%, FreeSurfer 38%) 결과지 판정은 합으로 둔다. 결과지 판정선(z < -1.645)에서는 정상인 6.2%가 걸리고 인지저하 39%를 잡는다. (위 AUC 표는 장비 항 없는 기준표 값)
- 같은 날 다시 찍은 영상 91쌍(분할 실패 1쌍 제외): 해마 합 부피 차이 중앙값 0.7% (ICC 0.986), 좌, 우 각각 1.1%. 두개내 부피 차이 중앙값 1.4% (r = 0.96). 결과지 z 차이는 95%가 ±0.43 안이고, 91명 중 5명은 정상, 경계, 위축 판정이 바뀌었다 → **판정 경계(z -1, -1.645) 근처 ±0.4는 재촬영만으로도 뒤집힐 수 있다** (v0.3.1부터 `normative.near_cutoff`로 표시).

한계: U-Net 학습과 이전 기준표는 OASIS-1 한 기관의 1.5T 영상이고, 지금 기준표는 OASIS-3 한 기관의 3T 영상이다. 다른 기관 데이터(IXI)에서는 Guy's(Philips 1.5T)는 그대로 맞았지만 Hammersmith(Philips 3T)는 정상인 z가 평균 -1.13으로 치우쳤다. 정상 기준표는 42~93세 범위이고, 추가 학습 정답이 FreeSurfer 라벨이므로 FreeSurfer의 해마 경계 기준을 따른다.

요약 수치는 `research/results/`에 있다. MSD만으로 학습한 원래 가중치는 용량 때문에 넣지 않았다(담당자 보관).
