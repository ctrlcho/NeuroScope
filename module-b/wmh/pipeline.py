"""엔드투엔드 파이프라인.

  영상 + 조직분할
    -> 뇌실 마스크 / 심부 백질 영역        (preprocess.wm_territory)
    -> 조직 앵커 기반 강도 정규화 + 병변다움 점수 (preprocess.lesion_score)
    -> hysteresis 임계화 + 3D region growing      (segment)
    -> 부피, 개수, PV/deep, 유사등급               (metrics)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

from . import preprocess as pre
from . import segment as seg_mod
from . import metrics as met
from .config import Config


@dataclass
class Result:
    sid: str
    mask: np.ndarray
    score: np.ndarray
    territory: np.ndarray
    ventricles: np.ndarray
    dist_vent: np.ndarray
    stats: dict


def run(img, seg, priors, cfg: Config, voxel_mm=(1, 1, 1), sid: str = "",
        normative=None, leave_out_score=None, ventricles: np.ndarray | None = None) -> Result:
    territory, vent, dist_vent = pre.wm_territory(
        seg, priors, voxel_mm,
        p_wm_min=cfg.p_wm_min,
        p_gm_max=cfg.p_gm_max,
        wm_closing_mm=cfg.wm_closing_mm,
        erode_ventricle_mm=cfg.erode_ventricle_mm,
        erode_csf_mm=cfg.erode_csf_mm,
        exclude_cortex_mm=cfg.exclude_cortex_mm,
        fill_holes_2d=getattr(cfg, "fill_holes_2d", False))

    raw_score, anchors = pre.lesion_score(img, seg, territory, cfg, voxel_mm)

    if cfg.use_normative:
        if normative is None:
            raise ValueError("use_normative=True 인데 normative 지도가 없습니다")
        # leave_out_score: 이 피험자가 대조군의 일원이면 '병변을 넣기 전 원본 점수'를
        # 넘겨 기준 지도에서 자기 자신을 뺀다.
        score = pre.normative_deviation(raw_score, normative, cfg.normative_floor,
                                        leave_out_score)
        # 원점수 기준 상한(CSF 수준 어두움)과, 대조군에서 안정적으로 백질이었던
        # 위치(cover)만 남긴다.
        territory = territory & (raw_score < cfg.max_t)
        territory = territory & (normative["cover"] >= cfg.min_cover)
        mask = seg_mod.hysteresis_grow(score, territory, cfg.seed_t, cfg.grow_t)
        mask = seg_mod.cleanup(mask, voxel_mm, cfg.min_lesion_mm3)
    else:
        score = raw_score
        mask = seg_mod.segment(score, territory, cfg, voxel_mm)

    if ventricles is not None and ventricles.any():
        vent = ventricles.astype(bool)
        dist_vent = ndi.distance_transform_edt(~vent, sampling=voxel_mm).astype(np.float32)

    stats = met.lesion_metrics(mask, dist_vent, territory, voxel_mm,
                               cfg.periventricular_mm)
    stats["grade"] = met.grade_from_load(stats["lesion_load_pct"], cfg.grade_cuts_pct)
    stats.update({f"anchor_{k}": v for k, v in anchors.items() if isinstance(v, (int, float))})
    stats["sid"] = sid
    return Result(sid=sid, mask=mask, score=score, territory=territory,
                  ventricles=vent, dist_vent=dist_vent, stats=stats)


def run_subject(subject, priors, cfg: Config, normative=None, leave_out_score=None) -> Result:
    return run(subject.t1, subject.seg, priors, cfg, subject.voxel_mm, subject.sid,
               normative=normative, leave_out_score=leave_out_score)
