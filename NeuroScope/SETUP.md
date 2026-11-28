# NeuroScope 설치와 실행 안내 (빈 컴퓨터에서 시작)

아무것도 깔려 있지 않은 Windows 10/11 컴퓨터에서 NeuroScope(A 해마, B 백질 병변, C 뇌실)를 설치하고, 한 명을 분석하고, 데모 화면을 여는 데까지의 순서다.
시험한 환경: Windows 11 노트북, RTX 4060 Laptop 8GB, 28스레드, Python 3.11. 리눅스와 맥은 맨 아래 '다른 운영체제'를 본다.

## 0. 미리 알아둘 것

| 항목 | 내용 |
|---|---|
| 걸리는 시간 | 설치 1~2시간(내려받기 포함), 분석 1명 9~13분 (A 약 2분, C 1~2분, B 6~10분) |
| 디스크 | 가상환경, 모델, 결과용으로 20GB 이상 비워 두기 권장 |
| 인터넷 | 설치할 때와 C(HD-BET) 첫 실행 때 필요 |
| GPU | 없어도 된다(`--device cpu`, C가 느려짐). NVIDIA GPU가 있으면 C가 빠르다 |
| OASIS 자료 | 모듈 A가 OASIS-1 영상 10명을 기준 뇌(아틀라스)로 쓴다. **OASIS 약관상 저장소에 넣거나 나눠 줄 수 없으므로, 돌리는 사람이 각자 [oasis-brains.org](https://www.oasis-brains.org)에서 사용 신청 후 받아야 한다** |

## 1. 프로그램 설치

1. **Python 3.11**: python.org에서 Windows 64비트 설치 파일을 받아 설치한다. 첫 화면에서 "Add python.exe to PATH"를 체크한다.
   ```
   py -3.11 --version
   ```
   `Python 3.11.x`가 나오면 된다. (시험한 것은 3.11. C의 HD-BET 2.x는 3.10 이상 필요)
2. **NVIDIA 드라이버** (GPU가 있을 때만): 최신 드라이버를 설치하고 `nvidia-smi`에서 GPU 이름과 `CUDA Version`이 나오는지 본다. CUDA 툴킷은 따로 설치하지 않아도 된다(PyTorch에 들어 있음).

WSL(리눅스 하위 시스템)은 필요 없다. 영상 정합 라이브러리(antspyx)가 Windows용으로 바로 설치된다.

## 2. 코드 받기

제출한 압축 파일을 `C:\asdf`에 푼다. `C:\asdf\graduation-project` 아래에 `NeuroScope`, `module-a`, `module-b`, `module-c`가 보이면 된다. GitHub에서 받았다면 받은 폴더 이름을 `graduation-project`로 맞춘다.

## 3. 가상환경과 패키지

```
cd C:\asdf\graduation-project
py -3.11 -m venv C:\asdf\ns-env
C:\asdf\ns-env\Scripts\activate
python -m pip install --upgrade pip
pip install -r module-a\requirements.txt -r module-b\requirements.txt -r module-c\module_c\requirements.txt
pip install gradio==6.32.0
```

프롬프트 앞에 `(ns-env)`가 붙으면 가상환경이 켜진 것이다.

**GPU가 있으면** 위 설치가 PyTorch를 CPU판(`+cpu`)으로 깔 수 있으므로 GPU판으로 바꾼다:

```
pip install --force-reinstall --no-deps torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`2.14.1+cu130 True`가 나오면 된다. `False`이면 드라이버가 CUDA 13을 지원하지 않는 것이므로, `nvidia-smi`의 CUDA Version에 맞는 판을 pytorch.org의 설치 명령에서 골라 다시 깐다.

마지막으로:

```
pip check
```

`No broken requirements found.`가 나오면 된다.

모듈 B가 두개골 제거에 쓰는 표준 뇌 템플릿(MNI152, 약 11 MB)을 받는다. 압축 파일 용량 때문에 빼 두었다(인터넷 필요).

```
python module-b\scripts\fetch_template.py
```

`-> ...module-b\templates`가 나오면 된다.

## 4. OASIS-1 아틀라스 받기 (모듈 A)

OASIS-1(cross-sectional)에서 아래 10명의 FreeSurfer 폴더와 임상표를 받는다. 폴더에서 실제로 쓰는 파일은 `mri/orig.mgz`, `mri/aseg.mgz` 두 개뿐이다.

| 받을 것 | 사람 (disc) |
|---|---|
| FreeSurfer 폴더 | OAS1_0013, 0030 (disc1), 0062 (disc2), 0094 (disc3), 0135 (disc4), 0165, 0184 (disc5), 0268 (disc7), 0363 (disc9), 0424 (disc11) |
| 임상표 | `oasis_cross-sectional-5708aa0a98d82080.xlsx` (기준 뇌 10명의 eTIV를 읽음, csv로 바꿔도 됨) |

예: `C:\asdf\oasis1\FreeSurfer\` 아래에 disc 폴더째 또는 사람 폴더만 두고, 임상표는 `C:\asdf\oasis1\`에 받은 이름 그대로 둔다. 그리고 위치를 한 번만 등록한다:

```
setx OASIS1_FS C:\asdf\oasis1\FreeSurfer
setx OASIS1_TABLE C:\asdf\oasis1\oasis_cross-sectional-5708aa0a98d82080.xlsx
```

`setx`는 **새로 여는 창부터** 적용되므로 창을 닫고 다시 연다. (지금 창에만 쓰려면 `set OASIS1_FS=...`) 외장하드에 두었다면 분석할 때 연결되어 있어야 한다.

## 5. 설치 확인

```
C:\asdf\ns-env\Scripts\activate
cd C:\asdf\graduation-project
python NeuroScope\test_neuroscope.py
```

`통과`가 나오면 된다. 실제 영상을 처음 돌릴 때 C가 HD-BET 모델을 인터넷에서 내려받는다(한 번만).

## 6. 입력 영상

| 입력 | 필수 | 내용 |
|---|---|---|
| T1 | 예 | 3D T1 강조 영상, NIfTI(`.nii`/`.nii.gz`) |
| FLAIR | 백질 병변(B)에 필요 | NIfTI. 없으면 B는 건너뛰고 A, C만 나온다 |
| FLAIR와 같은 이름의 `.json` | 권장 | 장비 이름과 슬라이스 간격을 자동으로 읽는다. 없으면 B는 기본 장비(Biograph) 기준으로 계산하고 경고를 단다. `--scanner`로 직접 줄 수도 있다 |
| 나이, 성별 | 예 | 정상인 대비(z) 계산에 필요. 성별은 `F`/`M` |

DICOM이면 dcm2niix로 NIfTI로 바꾼다(같은 이름의 `.json`도 만들어 준다). OASIS-3는 T1w와 FLAIR를 json과 함께 받는다.

## 7. 한 명 분석

```
python NeuroScope\neuroscope.py one --t1 C:\data\S01_T1w.nii.gz --flair C:\data\S01_FLAIR.nii.gz --age 74 --sex F --id S01 --out C:\asdf\ns-run\S01
python NeuroScope\summary_figure.py C:\asdf\ns-run\S01\result.json C:\asdf\ns-run\S01\summary.png
```

- GPU가 없으면 첫 줄 끝에 `--device cpu`를 붙인다.
- `C:\asdf\ns-run\S01\` 아래에 `result.json`(전체 결과), `A\overlay.png`(해마), `C\S01_overlay.png`(뇌실), `B\wmh_mask.nii.gz`(병변), `summary.png`(결과지)가 생긴다.
- 결과 폴더는 저장소(`graduation-project`) **밖**에 둔다. 사람별 결과는 깃에 올리지 않는다.

## 8. 데모 화면

1. 실행할 영상 목록을 만든다. 메모장으로 `C:\asdf\ns-run\demo_cases.csv`:
   ```
   id,t1,flair,age,sex,scanner
   S01,C:\data\S01_T1w.nii.gz,C:\data\S01_FLAIR.nii.gz,74,F,
   ```
2. 연다:
   ```
   python NeuroScope\demo.py --cases C:\asdf\ns-run\demo_cases.csv --out C:\asdf\ns-run\demo_out
   ```
   GPU가 없으면 끝에 `--device cpu`를 붙인다. 브라우저가 `http://127.0.0.1:7860`으로 열린다. 이 컴퓨터에서만 열리고 공개 링크는 만들지 않는다. 검은 창을 닫으면 데모도 꺼진다.
3. **실행** 탭에서 실행을 누르면 A → C → B 순서로 끝나는 대로 결과가 뜨고, 마지막에 결과지가 나온다. 결과는 `demo_out` 아래에 쌓이고 **저장된 결과** 탭에서 다시 볼 수 있다.
4. 미리 돌린 다른 결과도 보려면 `--saved <결과 폴더들의 상위 폴더>`를, 그 결과의 백질 병변 그림까지 보려면 `--list <목록 CSV>`를 더한다. `--featured 이름1 이름2`로 고른 결과를 목록 맨 위에 둔다.

더블클릭으로 열고 싶으면 `C:\asdf\ns-run\run_demo.bat`를 만든다(저장소 밖):

```
@echo off
call C:\asdf\ns-env\Scripts\activate.bat
cd /d C:\asdf\graduation-project
python NeuroScope\demo.py --cases C:\asdf\ns-run\demo_cases.csv --out C:\asdf\ns-run\demo_out
pause
```

(`setx`를 안 했다면 `call` 다음 줄에 `set OASIS1_FS=...`, `set OASIS1_TABLE=...`를 넣는다.)

데모 전에: 전원을 연결하고 다른 프로그램을 닫는다. 인터넷 없이도 열리는지 전날 한 번 확인한다.

## 9. 여러 명 (선택)

목록 CSV로 한꺼번에 돌리고 `summary.csv` 한 장으로 모으는 법, 나눠 돌리기(`--part`), 실패한 사람만 다시 돌리기(`--redo-errors`), 정상 기준과 종합 점수 다시 만들기는 `NeuroScope/README.md`에 있다.

## 10. 창을 새로 열 때마다

```
C:\asdf\ns-env\Scripts\activate
cd C:\asdf\graduation-project
```

(`setx`를 안 했다면 `set OASIS1_FS=...`, `set OASIS1_TABLE=...`도)

## 11. 문제가 생기면

| 증상 | 원인 | 해결 |
|---|---|---|
| A: `OASIS-1 FreeSurfer에서 OAS1_xxxx를 찾을 수 없음` | `OASIS1_FS`가 이 창에 없음, 또는 외장하드 미연결 | 4번 확인, 창 새로 열기 |
| C: `[WinError 2] 지정된 파일을 찾을 수 없습니다` | 가상환경을 안 켜서 `hd-bet` 명령을 못 찾음 | `C:\asdf\ns-env\Scripts\activate` 후 다시 |
| `torch.cuda.is_available()`가 `False`, 버전에 `+cpu` | 패키지 설치 중 CPU판 PyTorch로 바뀜 | 3번의 GPU판 재설치 |
| `No space left on device` | 디스크 부족 | 공간 확보 후 같은 명령에 `--redo-errors`를 붙여 다시 |
| 데모 화면 곳곳에 "오류" | 결과 폴더가 `--out`, `--saved` 밖에 있어 화면이 그림을 못 읽음 | 그 폴더를 `--out`이나 `--saved`로 준다 |
| 그림의 한글이 네모로 나옴 | 한글 글꼴 없음 | Windows는 맑은 고딕이 기본으로 있음. 리눅스는 아래 참고 |
| 같은 영상을 다시 돌렸더니 B 병변 부피가 0.5 mL쯤 다름 | B의 영상 맞추기(ANTs)가 무작위 표본을 씀 (A는 난수를 고정해 같은 값) | 정상. 판정이 바뀔 크기는 아님 |

## 12. 다른 운영체제

- **리눅스, Colab**: 같은 `pip install` 명령을 쓴다. 가상환경은 `source ns-env/bin/activate`, 경로 등록은 `export OASIS1_FS=...`. 한글 글꼴은 `apt install fonts-noto-cjk`. GPU판 PyTorch는 pytorch.org 명령을 따른다.
- **맥**: 시험하지 않았다. antspyx는 맥용 휠이 있다. CUDA가 없으므로 `--device cpu`로 돌린다.

## 약관 (OASIS)

OASIS 영상, 사람별 결과(`result.json`, `summary.csv`), 사람 번호가 든 목록 CSV는 저장소에 올리거나 다른 사람에게 주지 않는다. 깃에는 코드와 계수와 집계만 올린다.
