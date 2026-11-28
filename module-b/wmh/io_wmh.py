"""MICCAI 2017 WMH Segmentation Challenge 데이터 로더.

디렉토리 구조 (사이트마다 깊이가 다르다)
  training/Utrecht/<id>/                       <- 2단
  training/Singapore/<id>/
  training/Amsterdam/GE3T/<id>/                <- 3단 (스캐너 층이 하나 더)
      orig/  3DT1.nii.gz  3DT1_mask.nii.gz  FLAIR.nii.gz  T1.nii.gz
             reg_3DT1_to_FLAIR.txt  [FLAIR_mask.nii.gz  T1_mask.nii.gz]
      pre/   3DT1.nii.gz  FLAIR.nii.gz  T1.nii.gz     <- 바이어스 보정판
      wmh.nii.gz                                      <- 전문가 정답

OASIS-1 과 다른 점 세 가지 (파이프라인 설계에 직접 영향)
--------------------------------------------------------
1. **FLAIR, T1 이 이미 정답과 같은 격자에 있다.** 정합할 필요가 없다.
   `reg_3DT1_to_FLAIR.txt` 는 고해상도 3DT1 을 FLAIR 격자로 옮길 때만 쓴다.
2. **복셀이 심하게 비등방이다.** 면내 ~1mm, 슬라이스 **3mm**.
   mm 단위 형태학 연산을 복셀 반복횟수로 환산하면 z 축이 3배 과하게 처리된다.
   -> `wmh.morph.ball` 로 축별 반지름을 맞춘 구조요소를 쓴다.
3. **조직 분할과 두개골 제거가 딸려 오지 않는다.** OASIS-1 의 FSL_SEG 가 없다.
   - 뇌 마스크: `orig/3DT1_mask.nii.gz` 를 elastix 변환으로 FLAIR 격자에 리샘플
   - 조직 분할: FLAIR 격자의 T1 에 1D 3성분 GMM (CSF < GM < WM)

정답 라벨 규약 (챌린지 공식)
    0 = 배경/정상, 1 = WMH, **2 = 기타 병변(평가에서 제외)**
2 를 배경으로 보면 거짓양성으로 잡혀 Dice 가 부당하게 깎인다. 반드시 마스킹한다.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

CSF, GM, WM = 1, 2, 3
SITES = ("Utrecht", "Amsterdam", "Singapore")


# --------------------------------------------------------------------------
# 피험자 목록
# --------------------------------------------------------------------------
def list_subjects(root: str, split: str = "training") -> list:
    """`(site, scanner|'', sid, dir)` 목록. 사이트별 폴더 깊이 차이를 흡수한다."""
    base = os.path.join(root, split)
    if not os.path.isdir(base):
        raise SystemExit(f"WMH 데이터가 없습니다: {base}\n"
                         f"  python3 scripts/download_wmh.py training 로 먼저 받으세요.")
    out = []
    for p in sorted(glob.glob(base + "/*/*/wmh.nii.gz") +
                    glob.glob(base + "/*/*/*/wmh.nii.gz")):
        d = os.path.dirname(p)
        parts = os.path.relpath(d, base).split(os.sep)
        if len(parts) == 2:
            site, scanner, sid = parts[0], "", parts[1]
        else:
            site, scanner, sid = parts[0], parts[1], parts[2]
        out.append((site, scanner, sid, d))
    return sorted(out, key=lambda r: (r[0], r[1], int(r[2]) if r[2].isdigit() else 0))


# --------------------------------------------------------------------------
# elastix EulerTransform 적용
# --------------------------------------------------------------------------
def read_elastix_euler(path: str) -> dict:
    """elastix TransformParameters 파일에서 필요한 항목만 읽는다."""
    txt = open(path, errors="ignore").read()

    def grab(key, cast=float):
        m = re.search(r"\(" + key + r"\s+([^)]*)\)", txt)
        if not m:
            return None
        toks = m.group(1).replace('"', "").split()
        vals = [cast(t) for t in toks]
        return vals[0] if len(vals) == 1 else vals

    kind = grab("Transform", str)
    if kind != "EulerTransform":
        raise ValueError(f"예상과 다른 변환입니다: {kind} ({path})")
    zyx = str(grab("ComputeZYX", str)).lower() in ("true", "1")
    return {"params": np.array(grab("TransformParameters"), float),
            "center": np.array(grab("CenterOfRotationPoint"), float),
            "compute_zyx": zyx}


def _euler_matrix(ax: float, ay: float, az: float, compute_zyx: bool) -> np.ndarray:
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], float)
    # ITK Euler3DTransform: ComputeZYX=true -> Rz*Ry*Rx, false -> Rz*Rx*Ry
    return (Rz @ Ry @ Rx) if compute_zyx else (Rz @ Rx @ Ry)


# ITK 는 LPS, NIfTI 는 RAS 세계좌표를 쓴다.
_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def resample_to(moving: nib.Nifti1Image, fixed: nib.Nifti1Image,
                euler: dict | None = None, order: int = 1) -> np.ndarray:
    """moving 을 fixed 격자로 리샘플. elastix 변환은 fixed 점 -> moving 점으로 매핑한다.

    합성 행렬 한 개로 끝낸다:
        j_moving = inv(A_mov) . F . E . F . A_fix . i_fixed
    (F = RAS<->LPS 부호 뒤집기, E = 4x4 Euler 변환)
    """
    E = np.eye(4)
    if euler is not None:
        R = _euler_matrix(*euler["params"][:3], euler["compute_zyx"])
        t = euler["params"][3:6]
        c = euler["center"]
        E[:3, :3] = R
        E[:3, 3] = c + t - R @ c
    M = np.linalg.inv(moving.affine) @ _LPS @ E @ _LPS @ fixed.affine
    src = np.asanyarray(moving.dataobj).astype(np.float32)
    return ndi.affine_transform(src, M[:3, :3], offset=M[:3, 3],
                                output_shape=fixed.shape, order=order,
                                mode="constant", cval=0.0)


# --------------------------------------------------------------------------
# 조직 분할 (FLAIR 격자의 T1 에 1D 3성분 GMM)
# --------------------------------------------------------------------------
def gmm3_labels(img: np.ndarray, brain: np.ndarray, iters: int = 60,
                bins: int = 256) -> np.ndarray:
    """뇌 안 T1 강도를 3성분 정규혼합으로 나눠 CSF/GM/WM 라벨을 만든다.

    히스토그램 위에서 EM 을 돌리므로 복셀 수와 무관하게 빠르다(수백만 복셀도 ~20ms).
    평균이 낮은 순서로 CSF(1) < GM(2) < WM(3) 을 배정한다.

    주의: T1 에서 백질 병변은 정상 백질보다 어두워 GM 으로 분류되기 쉽다.
    이것은 버그가 아니라 의도된 동작이다 - `wm_territory` 의 형태학적 닫힘이
    병변 구멍을 백질 영역으로 회수하기 때문에, 병변이 영역 안에 들어온다.
    """
    v = img[brain].astype(np.float64)
    v = v[np.isfinite(v)]
    if v.size < 1000:
        return np.zeros(img.shape, np.uint8)
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo:
        return np.where(brain, WM, 0).astype(np.uint8)
    h, e = np.histogram(v, bins=bins, range=(lo, hi))
    x = 0.5 * (e[1:] + e[:-1])
    h = h.astype(np.float64)
    h /= h.sum()

    # 초기값: 분위수로 세 덩어리
    mu = np.percentile(v, [15, 50, 85]).astype(np.float64)
    sd = np.full(3, max((hi - lo) / 8.0, 1e-3))
    w = np.full(3, 1 / 3.0)
    for _ in range(iters):
        p = w[None, :] * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        s = p.sum(1, keepdims=True)
        s[s <= 0] = 1.0
        r = p / s                       # (bins, 3) 책임도
        rh = r * h[:, None]
        nk = rh.sum(0)
        nk[nk <= 0] = 1e-12
        mu_new = (rh * x[:, None]).sum(0) / nk
        var = (rh * (x[:, None] - mu_new) ** 2).sum(0) / nk
        sd_new = np.sqrt(np.maximum(var, ((hi - lo) / bins) ** 2))
        w = nk / nk.sum()
        if np.allclose(mu_new, mu, atol=1e-4 * max(abs(hi), 1.0)):
            mu, sd = mu_new, sd_new
            break
        mu, sd = mu_new, sd_new

    o = np.argsort(mu)                  # 어두운 것부터 CSF, GM, WM
    mu, sd, w = mu[o], sd[o], w[o]
    d = img[brain].astype(np.float32)[:, None]
    lp = (-0.5 * ((d - mu) / sd) ** 2) - np.log(sd) + np.log(np.maximum(w, 1e-12))
    lab = np.zeros(img.shape, np.uint8)
    lab[brain] = (np.argmax(lp, axis=1) + 1).astype(np.uint8)
    return lab


# --------------------------------------------------------------------------
# 피험자 하나 읽기
# --------------------------------------------------------------------------
@dataclass
class WMHSubject:
    sid: str                  # "Utrecht/0", "Amsterdam/GE3T/132"
    site: str
    scanner: str
    dir: str
    flair: np.ndarray
    t1: np.ndarray
    seg: np.ndarray           # {0,1,2,3}
    brain: np.ndarray         # bool
    gt: np.ndarray            # bool, 라벨 1 = WMH
    other: np.ndarray         # bool, 라벨 2 = 기타 병변 (평가 제외)
    voxel_mm: tuple
    affine: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def eval_mask(self) -> np.ndarray:
        """Dice 를 계산할 유효 영역. 라벨 2 는 빼야 한다."""
        return ~self.other

    @property
    def voxel_volume_mm3(self) -> float:
        return float(np.prod(self.voxel_mm))


def load_subject(d: str, stage: str = "pre", tissue: bool = True) -> WMHSubject:
    """피험자 폴더 하나를 읽는다. `stage`: 'pre'(바이어스 보정) 또는 'orig'."""
    parts = os.path.normpath(d).split(os.sep)
    idx = parts.index("training") if "training" in parts else parts.index("test")
    rel = "/".join(parts[idx + 1:])
    site = parts[idx + 1]
    scanner = parts[idx + 2] if len(parts) - idx == 4 else ""

    fl_img = nib.load(os.path.join(d, stage, "FLAIR.nii.gz"))
    t1_img = nib.load(os.path.join(d, stage, "T1.nii.gz"))
    gt_img = nib.load(os.path.join(d, "wmh.nii.gz"))
    if fl_img.shape != gt_img.shape:
        raise ValueError(f"{rel}: FLAIR {fl_img.shape} != wmh {gt_img.shape}")

    flair = np.asanyarray(fl_img.dataobj).astype(np.float32)
    t1 = np.asanyarray(t1_img.dataobj).astype(np.float32)
    g = np.asanyarray(gt_img.dataobj)

    brain = brain_mask(d, fl_img)
    seg = gmm3_labels(t1, brain) if tissue else np.where(brain, WM, 0).astype(np.uint8)

    return WMHSubject(
        sid=rel, site=site, scanner=scanner, dir=d,
        flair=flair, t1=t1, seg=seg, brain=brain,
        gt=(g == 1), other=(g == 2),
        voxel_mm=tuple(float(z) for z in fl_img.header.get_zooms()[:3]),
        affine=fl_img.affine,
        meta={"stage": stage,
              "gt_ml": float((g == 1).sum() * np.prod(fl_img.header.get_zooms()[:3]) / 1000.0),
              "other_ml": float((g == 2).sum() * np.prod(fl_img.header.get_zooms()[:3]) / 1000.0)})


def brain_mask(d: str, fixed: nib.Nifti1Image) -> np.ndarray:
    """FLAIR 격자의 뇌 마스크.

    우선순위
      1. `orig/FLAIR_mask.nii.gz` 가 있으면 그대로 쓴다 (20명)
      2. 없으면 `orig/3DT1_mask.nii.gz` 를 elastix 변환으로 리샘플 (60명 전원)
    """
    direct = os.path.join(d, "orig", "FLAIR_mask.nii.gz")
    if os.path.exists(direct):
        m = np.asanyarray(nib.load(direct).dataobj) > 0.5
        if m.shape == fixed.shape:
            return _tidy(m)

    mv = os.path.join(d, "orig", "3DT1_mask.nii.gz")
    tf = os.path.join(d, "orig", "reg_3DT1_to_FLAIR.txt")
    if not os.path.exists(mv):
        raise FileNotFoundError(f"뇌 마스크를 만들 수 없습니다: {d}")
    euler = read_elastix_euler(tf) if os.path.exists(tf) else None
    r = resample_to(nib.load(mv), fixed, euler, order=1)
    return _tidy(r > 0.5)


def _tidy(m: np.ndarray) -> np.ndarray:
    """최대 연결성분만 남기고 슬라이스별로 구멍을 메운다."""
    m = m.astype(bool)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    for k in range(m.shape[2]):          # 슬라이스가 두꺼워 3D fill 은 과하다
        m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
    return m
