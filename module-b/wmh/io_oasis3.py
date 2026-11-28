"""OASIS-3 (BIDS) 로더.

디렉토리 구조 (공식 `download_oasis_scans_bids.sh` 결과)
  oasis3/sub-OAS3XXXX/ses-dNNNN/anat/
      sub-OAS3XXXX_ses-dNNNN_FLAIR.nii.gz   (+ .json)
      sub-OAS3XXXX_ses-dNNNN_run-01_T1w.nii.gz   <- T1 이 여러 개면 run-01 을 쓴다
      sub-OAS3XXXX_ses-dNNNN_run-02_T1w.nii.gz

WMH 챌린지와 다른 점 (파이프라인 설계에 직접 영향)
------------------------------------------------
1. **FLAIR 와 T1 이 서로 다른 격자에 있다.** 챌린지는 주최측이 T1 을 FLAIR 격자에
   맞춰 줬지만 여기는 크기, 방향(LAS vs RAS), 해상도가 다 다르다.
   -> T1 을 FLAIR 로 강체 정합(같은 세션, 같은 머리)해서 조직분할을 FLAIR 격자로 옮긴다.
2. **FLAIR 슬라이스가 더 두껍다.** 2D 촬영, 두께 5 mm (Biograph mMR) 또는
   두께 5 mm + 간격 1 mm = 6 mm (TrioTim). 챌린지는 ~3 mm.
3. **조직분할, 뇌 마스크가 없다.** 챌린지와 똑같이 MNI 템플릿 정합으로 뇌 마스크,
   Atropos 로 조직분할을 만든다. 다만 **1 mm T1 원공간에서** 만든 뒤 FLAIR 로 옮긴다
   (챌린지에서는 3 mm FLAIR 격자에 리샘플된 T1 밖에 없었다).
4. **정답 마스크가 없다.** Dice 는 계산할 수 없다. 대신 임상 변수(나이, CDR, MMSE)와의
   관계, 종단 일관성, 눈 검사(QC 그림)로 타당성을 본다.

세션 ID 규약: 폴더 `sub-OAS3XXXX/ses-dNNNN` <-> NITRC 세션 `OAS3XXXX_MR_dNNNN`.
`dNNNN` 은 피험자 등록일로부터 경과한 **일수**다.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

CSF, GM, WM = 1, 2, 3


def default_root() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for c in (os.environ.get("OASIS3_ROOT", ""),
              os.path.join(os.path.dirname(here), "oasis3"),
              os.path.expanduser("~/0_repos/ku/oasis3")):
        if c and os.path.isdir(c) and glob.glob(os.path.join(c, "sub-*")):
            return c
    raise SystemExit("OASIS-3 데이터를 찾지 못했습니다. OASIS3_ROOT 환경변수로 알려주세요.\n"
                     "  oasis-scripts/download_scans/download_oasis_scans_bids.sh 로 먼저 받으세요.")


def session_label(subject: str, days: int) -> str:
    return f"{subject}_MR_d{days:04d}"


def parse_label(label: str):
    """'OAS3XXXX_MR_dNNNN' -> ('OAS3XXXX', NNNN)."""
    m = re.match(r"(OAS3\d{4})_MR_d(\d+)", label)
    if not m:
        raise ValueError(label)
    return m.group(1), int(m.group(2))


def _pick_t1(files: list) -> str | None:
    """T1 이 여러 개면 run-01 (첫 촬영)을 쓴다. 없으면 이름순 첫 번째."""
    files = sorted(files)
    if not files:
        return None
    for f in files:
        if "run-01" in os.path.basename(f):
            return f
    return files[0]


@dataclass
class SessionFiles:
    label: str          # OAS3XXXX_MR_dNNNN
    subject: str        # OAS3XXXX
    days: int           # NNNN
    anat: str
    flair: str
    t1: str
    flair_json: dict = field(default_factory=dict)


def list_sessions(root: str | None = None) -> list:
    """FLAIR 와 T1 이 둘 다 있는 세션만 돌려준다."""
    root = root or default_root()
    out = []
    for anat in sorted(glob.glob(os.path.join(root, "sub-*", "ses-*", "anat"))):
        sub = os.path.basename(os.path.dirname(os.path.dirname(anat)))[4:]
        ses = os.path.basename(os.path.dirname(anat))[4:]           # dNNNN
        fl = sorted(glob.glob(os.path.join(anat, "*_FLAIR.nii.gz")))
        t1 = _pick_t1(glob.glob(os.path.join(anat, "*_T1w.nii.gz")))
        if not fl or not t1:
            continue
        js = fl[0].replace(".nii.gz", ".json")
        meta = {}
        if os.path.exists(js):
            try:
                meta = json.load(open(js))
            except Exception:
                meta = {}
        days = int(ses[1:])
        out.append(SessionFiles(label=session_label(sub, days), subject=sub, days=days,
                                anat=anat, flair=fl[0], t1=t1, flair_json=meta))
    return out


def scanner_of(meta: dict) -> str:
    m = meta.get("ManufacturersModelName") or meta.get("ManufacturerModelName") or "?"
    return str(m).replace(" ", "_")


def slice_mm(meta: dict) -> float:
    """슬라이스 중심 간격 (두께 + 간격). TrioTim 은 두께 5 mm 이지만 간격이 6 mm."""
    v = meta.get("SpacingBetweenSlices") or meta.get("SliceThickness")
    return float(v) if v is not None else float("nan")


@dataclass
class OASIS3Session:
    sid: str
    subject: str
    days: int
    scanner: str
    flair: np.ndarray       # N4 보정된 FLAIR (원 격자)
    t1: np.ndarray          # FLAIR 격자로 옮긴 T1 (QC 용)
    seg: np.ndarray         # {0,1,2,3} FLAIR 격자
    brain: np.ndarray       # bool
    voxel_mm: tuple
    affine: np.ndarray
    meta: dict = field(default_factory=dict)


def cache_key(cache_dir: str, label: str) -> str:
    return os.path.join(cache_dir, label + ".npz")


# 조직분할이 무너진 경우를 거르는 범위 (WMH 챌린지 eval_wmh.py 와 같은 값).
WM_PLAUSIBLE = (200.0, 900.0)


def pick_seg(z, mode: str = "auto"):
    lo, hi = WM_PLAUSIBLE
    if mode == "atropos":
        return z["seg_atropos"], "atropos"
    if mode == "gmm":
        return z["seg_gmm"], "gmm"
    if lo <= float(z["a_wm"]) <= hi:
        return z["seg_atropos"], "atropos"
    if lo <= float(z["g_wm"]) <= hi:
        return z["seg_gmm"], "gmm"
    return z["seg_atropos"], "atropos(둘 다 의심)"


def load_session(sf: SessionFiles, cache_dir: str, seg_mode: str = "auto") -> OASIS3Session:
    """`prep_oasis3.py` 가 만든 캐시를 읽는다. 원본 NIfTI 는 affine 만 본다."""
    import nibabel as nib
    k = cache_key(cache_dir, sf.label)
    if not os.path.exists(k):
        raise FileNotFoundError(f"{sf.label}: 전처리 캐시가 없습니다. scripts/prep_oasis3.py 먼저.")
    z = np.load(k)
    seg, which = pick_seg(z, seg_mode)
    img = nib.load(sf.flair)
    return OASIS3Session(
        sid=sf.label, subject=sf.subject, days=sf.days, scanner=scanner_of(sf.flair_json),
        flair=z["flair_n4"].astype(np.float32), t1=z["t1_on_flair"].astype(np.float32),
        seg=np.asarray(seg), brain=np.asarray(z["brain"]),
        voxel_mm=tuple(float(v) for v in z["zooms"]), affine=img.affine,
        meta={"seg_used": which, "brain_ml": float(z["brain_ml"]),
              "a_wm": float(z["a_wm"]), "g_wm": float(z["g_wm"]),
              "reg_mi": float(z["reg_mi"]), "slice_mm": slice_mm(sf.flair_json)})
