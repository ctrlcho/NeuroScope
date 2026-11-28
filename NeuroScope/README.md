# NeuroScope 통합 실행

T1(+FLAIR) 한 명분을 넣으면 세 모듈을 차례로 돌리고 결과를 `result.json` 하나로 합친다.

```
A 해마 (T1) ──► 두개내 부피 ─────────────┐
C 뇌실 (T1, HD-BET) ──► 뇌실 마스크 ──────┼──► B WMH (FLAIR + T1) ──► result.json
                                          │
장비 이름: --scanner > FLAIR json > T1 json ┘ (A에 넘김, B는 FLAIR json에서 직접 읽음)
```

- 한 모듈이 실패해도 나머지는 계속 돈다. 실패 내용은 `errors`에, 경고는 `summary.warnings`에 남는다.
- C가 실패하면 B는 자기 뇌실로, A가 실패하면 B는 z 없이 부피만 낸다.

## 준비

빈 컴퓨터에서 처음 설치하는 순서(파이썬, 깃, GPU, OASIS-1 아틀라스, 데모까지)는 [`SETUP.md`](SETUP.md)에 있다.

```bash
pip install -r module-a/requirements.txt -r module-b/requirements.txt -r module-c/module_c/requirements.txt
export OASIS1_FS=/content/drive/MyDrive/oasis1/FreeSurfer
export OASIS1_TABLE=/content/drive/MyDrive/oasis1/oasis_cross-sectional-5708aa0a98d82080.xlsx
```

- A는 OASIS-1 아틀라스(FreeSurfer 폴더 10명)와 임상표가 필요하다 → `module-a/README.md` '데이터 준비'. OASIS 약관상 저장소에 넣거나 나눠 줄 수 없으므로 돌리는 사람이 각자 OASIS-1을 받아야 한다.
- 저장소에 들어 있는 것: A 해마 모델 5개(`module-a/weights`), A, B, C 정상 기준표, B 기준 정보(`module-b/wmh/ref_o3.json`).
- Windows(cmd)에서는 창을 열 때마다 가상환경을 켜고 경로를 준다. 가상환경을 안 켜면 C가 `hd-bet`을 못 찾고, 경로가 없으면 A가 아틀라스를 못 찾는다.

```
C:\asdf\ns-env\Scripts\activate
set OASIS1_FS=C:\asdf\oasis1\FreeSurfer
set OASIS1_TABLE=C:\asdf\oasis1\oasis_cross-sectional-5708aa0a98d82080.xlsx
```

- C의 HD-BET 모델은 처음 실행할 때 자동으로 내려받는다.
- OASIS-3는 **T1w와 FLAIR를 json과 함께** 받아야 한다. FLAIR json이 없으면 B는 장비와 슬라이스 간격을 몰라 기본값(Biograph)으로 계산하고 경고를 단다.

## 한 명

```bash
python NeuroScope/neuroscope.py one --t1 t1.nii.gz --flair flair.nii.gz --age 74 --sex F --id S01 --out out/S01
```

`--device cpu`로 GPU 없이도 돈다(HD-BET이 느려짐). 코드에서는 `from neuroscope import analyze`.

## 여러 명

목록 CSV (`id,t1,flair,age,sex`는 필수, `scanner`는 선택, 그 밖의 열은 결과표로 그대로 넘어감):

```
id,t1,flair,age,sex,scanner,cdr
S01,/data/S01_T1w.nii.gz,/data/S01_FLAIR.nii.gz,74,F,TrioTim,0
```

```bash
python NeuroScope/neuroscope.py batch list.csv out --limit 100
```

- `result.json`이 이미 있는 사람은 건너뛴다. 끊기면 같은 명령을 다시 실행하면 이어서 돈다.
- 실패한 사람도 `result.json`(errors 포함)이 남아 건너뛴다. 실패한 사람만 다시 돌리려면 `--redo-errors`를 붙인다.
- 비어 있거나 깨진 `result.json`은 없는 것으로 보고 다시 돈다.
- ANTs 임시 파일은 사람마다 따로 만든 임시 폴더에 쓰고 끝나면 지운다(안 지우면 수백 명 뒤 디스크가 찬다).
- 끝나면 `out/summary.csv`에 한 줄씩 모은다: 입력 열 + `a_total_mm3, a_z, icv_cm3, a_usable, wmh_ml, b_z, b_usable, b_scanner, ventricle_ml, brain_mask_ml, c_z, c_usable, comp_z, errors`
- `--part 2/3`: 목록을 3조각으로 나눠 2번째만 돈다. 터미널 3개에서 `1/3`~`3/3`를 동시에 돌리면 된다. 이때 프로세스마다 `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`로 ANTs 스레드를 나눠 준다(예: 28스레드 → 9씩).

시간 (1명):

| 환경 | A | C | B | 818명 |
|---|---|---|---|---|
| Colab 무료 (2코어 CPU) | 약 2분 | 약 2분 + HD-BET | 약 6분 | 약 110시간 |
| 노트북 (RTX 4060, 28스레드, 3개 동시) | 20~70초 | 약 40초 | 4~5분 | 30~38시간 |


## 데모 화면 (Gradio, 이 컴퓨터에서만 열림)

```bash
pip install gradio==6.32.0
python NeuroScope/demo.py --cases demo_cases.csv --out demo_out --saved out --list list.csv --featured 이름1 이름2
```

- **실행** 탭: `--cases` 목록의 영상을 골라 실행하면 A → C → B 순서로 끝나는 대로 결과와 그림이 뜨고, 마지막에 결과지가 나온다. 결과는 `--out` 아래 `이름_날짜시간` 폴더에 쌓인다.
- **저장된 결과** 탭: `--out`과 `--saved` 폴더의 결과를 골라 바로 본다. `--featured`로 고른 이름이 맨 위에 온다. 백질 병변 그림은 FLAIR 경로(`--list`)가 있으면 처음 볼 때 만든다.
- `127.0.0.1`에서만 열리고 공개 링크(share)를 만들지 않는다. 목록 CSV와 결과 폴더는 사람별 자료라 저장소 밖에 둔다.
- 노트북에서 1명은 9~13분 걸린다(전원 연결, A 약 2분, C 1~2분, B 6~10분).
- 같은 영상을 다시 돌리면 A, C는 같은 값이 나온다. B는 영상 맞추기(ANTs)가 무작위로 표본을 뽑아 병변 부피가 0.5 mL 안팎 달라질 수 있다(OASIS-3 한 명 여러 번: 28.5~29.0 mL, z +0.87~+0.89).

## 결과

```
out/S01/
  result.json          subject, summary, A_hippocampus, B_wmh, C_ventricle, errors, runtime_s
  A/report.json, overlay.png
  C/S01_result.json, S01_ventricles.nii.gz, S01_overlay.png, S01_brain.nii.gz
  B/report.json, wmh_mask.nii.gz
```

`summary` (결과지, 데모 화면용):

| 항목 | 내용 |
|---|---|
| `hippocampus` / `wmh` / `ventricle` | `z`, `percentile`, `status`, `usable` (+ 해마 `near_cutoff`, WMH `lesion_volume_ml`, 뇌실 `ventricle_volume_ml`) |
| `status` | 해마: z < -1.645 위축 의심, -1.645~-1 경계 / WMH, 뇌실: z > 1.645 많음/큼, 1~1.645 경계 / 그 외 정상 범위 |
| `headline` | 요약 한 줄: 범위 밖, 경계, 정상 범위, 비교 불가, 사용 불가 지표 수와 이름 |
| `findings` | 사용 가능하고 5% 선을 넘은 지표의 한 줄 소견 |
| `warnings` | 결과를 믿기 어려운 경우: 모듈 실패, 분할 실패, 나이 범위 밖, 장비 불일치, B, C 자체 경고 (실패, 사용 불가가 먼저) |
| `notes` | 참고: 해마 판정선 근처(어느 선이고 어느 판정으로 바뀔 수 있는지), Evans 지수 범위 밖, 종합 점수에서 빠진 지표 |
| `composite` | 종합 점수 `z`, `percentile`, `status`(z > 1.645 높음), `missing`(빠진 지표). 기준은 `composite_model.json` |

z 방향은 A만 반대다(낮을수록 나쁨). B, C는 높을수록 나쁨.

결과지 그림 한 장 (`result.json` → PNG, 예시 입력은 `example_report.json`):

```bash
python NeuroScope/summary_figure.py out/S01/result.json out/S01/summary.png
```

- 모듈 결과가 없거나 사용 불가면 그 줄에 "결과 사용 불가"로 표시한다. 경고는 아래 소견 칸에 한 번만 나온다.
- C의 `small_ventricle`(20 mL 미만)은 정상인에게도 흔해(OASIS-3 818명 중 39%) 경고로 띄우지 않고 JSON에만 남긴다.

## 정상 기준과 종합 점수 다시 만들기

818명을 다시 돌리지 않고, 결과표(`summary.csv`)만으로 B, C 정상 기준과 종합 점수를 새로 만든 뒤 z를 다시 계산한다. `summary.csv`에 `cdr`, `cdr_gap_days` 열이 있어야 한다(목록 CSV에 넣어 두면 넘어감). 순서대로:

```bash
python module-b/scripts/build_norm_oasis3.py --merged out/summary.csv
python module-c/scripts/build_norm.py --csv out/summary.csv
python NeuroScope/neuroscope.py rescore list.csv out
python NeuroScope/build_composite.py out/summary.csv
python NeuroScope/neuroscope.py rescore list.csv out
```

- 공통: 결과를 쓸 수 없는 사람(`b_usable`, `c_usable`이 False)과 CDR이 촬영일과 365일 넘게 떨어진 사람은 뺀다. 결과 json에는 계수와 집계만 들어간다.
- B: 머리 크기는 표의 `icv_cm3`(모듈 A 두개내 부피)를 쓴다. 장비마다 정상인 퍼짐이 달라(OASIS-3 잔차 표준편차 Biograph 0.92, Trio 0.68, Vida 1.30) 정상인이 30명 넘는 장비는 장비별 표준편차로 z를 낸다(`sd_by_scanner`). 하나로 쓰면 Trio 정상인은 5% 선을 거의 안 넘고(0%) Vida는 8.5% 넘는다.
- C: HD-BET 버전은 설치된 것을 자동으로 적는다.
- `rescore`: 각 `result.json`의 B, C 정상 비교와 요약(`summary`)만 새 기준으로 다시 쓰고 `summary.csv`를 다시 만든다. A는 그대로 둔다.
- `build_composite.py`: 정상(CDR 0) vs 인지저하(CDR 0.5 이상)를 로지스틱 회귀로 구분하는 무게를 정한다. 무게가 "나쁜 쪽" 방향과 반대로 나오는 지표는 뺀다(OASIS-3에서는 뇌실: 해마와 상관 0.49라 해마를 넣은 뒤에는 무게가 음수). 점수는 정상인 분포로 z, 백분위를 낸다. 종합 점수 기준을 새로 만든 뒤 `rescore`를 한 번 더 해야 결과에 들어간다.
- 결과(OASIS-3, 교차검증 AUC): 해마만 0.798, 해마+백질 병변 0.799, 세 지표 0.797. 나이와 성별까지 넣으면 0.82지만 정상 대비 점수가 아니게 되어 쓰지 않는다.

## 확인

```bash
python NeuroScope/test_neuroscope.py
```

사람별 결과 폴더(`out/`)와 목록 CSV는 OASIS 약관상 깃에 올리지 않는다. 저장소 밖(예: Google Drive)에 둔다.
