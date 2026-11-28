"""OASIS-1 (cross-sectional) 데이터 로더.

디렉토리 구조
  <root>/OAS1_XXXX_MR1/
      OAS1_XXXX_MR1.txt                         # 인구통계, 임상 라벨
      PROCESSED/MPRAGE/T88_111/*masked_gfc.hdr  # 정규공간 T1 (176x208x176, 1mm, 두개골 제거됨)
      FSL_SEG/*fseg.hdr                         # FSL FAST 조직분할 1=CSF 2=GM 3=WM
"""
from __future__ import annotations

import os
import re
import glob
from dataclasses import dataclass
from typing import Optional

import numpy as np
import nibabel as nib

CSF, GM, WM = 1, 2, 3


@dataclass
class Subject:
    sid: str
    root: str
    t1: np.ndarray            # (176,208,176) float
    seg: np.ndarray           # 같은 shape, {0,1,2,3}
    voxel_mm: tuple           # (1.0,1.0,1.0)
    meta: dict                # age/sex/cdr/mmse/etiv/nwbv/...

    @property
    def voxel_volume_mm3(self) -> float:
        return float(np.prod(self.voxel_mm))


def _one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern} -> {len(hits)} matches")
    return hits[0]


def _parse_meta(txt_path: str) -> dict:
    """OASIS 세션 txt 에서 임상/인구통계 필드를 뽑는다. 값이 비면 None."""
    keys = {
        "AGE": "age", "M/F": "sex", "HAND": "hand", "EDUC": "educ",
        "SES": "ses", "CDR": "cdr", "MMSE": "mmse",
        "eTIV": "etiv", "ASF": "asf", "nWBV": "nwbv",
    }
    out = {v: None for v in keys.values()}
    with open(txt_path, "r", errors="ignore") as fh:
        for line in fh:
            m = re.match(r"^([A-Za-z/]+):\s*(.*)$", line.strip())
            if not m:
                continue
            k, v = m.group(1), m.group(2).strip()
            if k not in keys:
                continue
            if v == "":
                continue
            name = keys[k]
            if name in ("sex", "hand"):
                out[name] = v
            else:
                try:
                    out[name] = float(v)
                except ValueError:
                    out[name] = None
    return out


def list_subjects(root: str):
    return sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(root, "OAS1_*_MR*"))
        if os.path.isdir(p)
    )


def load_subject(root: str, sid: str) -> Subject:
    sdir = os.path.join(root, sid)
    # 파일명의 n3/n4 는 평균에 쓰인 MPRAGE 장수(3장 또는 4장)라 피험자마다 다르다.
    t1_hdr = _one(os.path.join(sdir, "PROCESSED", "MPRAGE", "T88_111",
                               f"{sid}_mpr_n*_anon_111_t88_masked_gfc.hdr"))
    seg_hdr = _one(os.path.join(sdir, "FSL_SEG",
                                f"{sid}_mpr_n*_anon_111_t88_masked_gfc_fseg.hdr"))

    t1_img = nib.load(t1_hdr)
    t1 = np.squeeze(np.asarray(t1_img.dataobj)).astype(np.float32)
    seg = np.squeeze(np.asarray(nib.load(seg_hdr).dataobj)).astype(np.uint8)
    if t1.shape != seg.shape:
        raise ValueError(f"{sid}: shape mismatch {t1.shape} vs {seg.shape}")

    zooms = tuple(float(z) for z in t1_img.header.get_zooms()[:3])
    meta = _parse_meta(os.path.join(sdir, f"{sid}.txt"))
    meta["sid"] = sid
    return Subject(sid=sid, root=root, t1=t1, seg=seg, voxel_mm=zooms, meta=meta)


def demographics_table(root: str) -> list:
    rows = []
    for sid in list_subjects(root):
        rows.append(_parse_meta(os.path.join(root, sid, f"{sid}.txt")) | {"sid": sid})
    return rows
