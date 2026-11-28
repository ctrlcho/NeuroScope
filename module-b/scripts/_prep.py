import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from wmh.io_oasis import load_subject, list_subjects
from wmh.preprocess import (build_priors, build_normative, wm_territory,
                                lesion_score, normative_deviation)
from wmh.config import Config
from wmh import cache
from wmh.paths import data_root

ROOT = data_root()


def setup(cfg=None):
    cfg = cfg or Config.for_modality("t1")
    pri = build_priors(ROOT, cache=cache.path("priors.npz"))
    nm = build_normative(ROOT, cfg, pri, cache=cache.path("normative_t1.npz"))
    return cfg, pri, nm


def prep(sid, cfg, pri, nm):
    """피험자 하나의 territory 와 편차 점수까지 계산 (임계화 직전 단계)."""
    s = load_subject(ROOT, sid)
    terr, _, dv = wm_territory(s.seg, pri, s.voxel_mm, p_wm_min=cfg.p_wm_min,
        p_gm_max=cfg.p_gm_max, wm_closing_mm=cfg.wm_closing_mm,
        erode_ventricle_mm=cfg.erode_ventricle_mm, erode_csf_mm=cfg.erode_csf_mm,
        exclude_cortex_mm=cfg.exclude_cortex_mm)
    raw, anchors = lesion_score(s.t1, s.seg, terr, cfg, s.voxel_mm)
    is_control = sid in list(nm["sids"])
    dev = normative_deviation(raw, nm, cfg.normative_floor, raw if is_control else None)
    # (대조군이면 leave-one-out 으로 자기 자신을 기준에서 제외)
    terr = terr & (raw < cfg.max_t) & (nm["cover"] >= cfg.min_cover)
    return s, terr, dev, dv, raw, anchors
