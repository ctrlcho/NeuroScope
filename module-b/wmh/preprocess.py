"""전처리: 조직 사전확률, 뇌실 마스크, 백질 영역(WM territory), 강도 정규화.

핵심 아이디어
-------------
OASIS-1 의 T88_111 영상은 **모든 피험자가 이미 같은 아틀라스 공간(Talairach-88,
176x208x176, 1mm)** 으로 정합되어 있다. 따라서 "젊은 건강 대조군에서 이 복셀이
백질일 확률" 같은 **집단 사전확률 지도**를 한 번 만들어두면 모든 피험자에 그대로 쓸 수 있다.

이걸 쓰는 이유: 시상, 기저핵 같은 심부 회백질은 T1 에서 백질보다 어둡기 때문에
그냥 두면 전부 "어두운 병변"으로 잡힌다. 아틀라스를 새로 들여오지 않고,
데이터 안의 젊은 대조군 15명만으로 이 문제를 해결한다.
"""
from __future__ import annotations

import os
import numpy as np
from scipy import ndimage as ndi

from .io_oasis import CSF, GM, WM, load_subject, list_subjects, demographics_table
from .morph import ball, is_anisotropic

ST = ndi.generate_binary_structure(3, 1)   # 6-이웃


# --------------------------------------------------------------------------
# 1. 조직 사전확률 (젊은 건강 대조군)
# --------------------------------------------------------------------------
def young_control_ids(root: str, max_age: float = 45.0) -> list:
    """CDR 라벨이 없는(= 젊은 대조군) 45세 미만 피험자."""
    rows = demographics_table(root)
    out = []
    for r in rows:
        if r["age"] is not None and r["age"] < max_age and r["cdr"] is None:
            out.append(r["sid"])
    return sorted(out)


def build_priors(root: str, cache: str | None = None, max_age: float = 45.0) -> dict:
    """젊은 대조군의 FAST 분할을 평균내 p_CSF / p_GM / p_WM 지도를 만든다."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}

    sids = young_control_ids(root, max_age)
    if len(sids) < 5:
        raise RuntimeError(f"젊은 대조군이 너무 적습니다: {len(sids)}명")

    acc = None
    for sid in sids:
        s = load_subject(root, sid)
        one = np.stack([(s.seg == CSF), (s.seg == GM), (s.seg == WM)]).astype(np.float32)
        acc = one if acc is None else acc + one
    acc /= len(sids)

    pri = {"p_csf": acc[0], "p_gm": acc[1], "p_wm": acc[2],
           "n": np.array(len(sids)), "sids": np.array(sids)}
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **pri)
    return pri


# --------------------------------------------------------------------------
# 2. 뇌실 마스크 (피험자별)
# --------------------------------------------------------------------------
def ventricle_mask(seg: np.ndarray, voxel_mm=(1, 1, 1),
                   deep_mm: float = 14.0, min_mm3: float = 800.0) -> np.ndarray:
    """CSF 라벨 중 뇌 표면에서 충분히 깊고 덩어리가 큰 것 = 뇌실.

    표면 근처의 뇌구(sulcal) CSF 를 걸러내기 위해 '깊이' 조건을 쓴다.
    """
    brain = seg > 0
    depth = ndi.distance_transform_edt(brain, sampling=voxel_mm)
    csf = seg == CSF
    core = csf & (depth > deep_mm)
    lab, n = ndi.label(core)
    if n == 0:
        return np.zeros_like(csf)
    vox = float(np.prod(voxel_mm))
    keep = [i for i in range(1, n + 1) if (lab == i).sum() * vox >= min_mm3]
    core = np.isin(lab, keep)
    # 깊이 조건 때문에 잘려나간 뇌실 가장자리를 CSF 안에서만 되살린다.
    if is_anisotropic(voxel_mm):
        # 슬라이스가 두꺼운 데이터: 복셀 반복 대신 물리 반지름 6mm 구조요소
        grown = ndi.binary_dilation(core, structure=ball(6.0, voxel_mm))
    else:
        grown = ndi.binary_dilation(core, ndi.generate_binary_structure(3, 1), iterations=6)
    return grown & csf


# --------------------------------------------------------------------------
# 3. 백질 영역(WM territory)
# --------------------------------------------------------------------------
def wm_territory(seg: np.ndarray, priors: dict | None, voxel_mm=(1, 1, 1),
                 p_wm_min: float = 0.95,
                 p_gm_max: float = 0.15,
                 wm_closing_mm: float = 3.0,
                 erode_ventricle_mm: float = 3.0,
                 erode_csf_mm: float = 1.5,
                 exclude_cortex_mm: float = 2.0,
                 fill_holes_2d: bool = False):
    """병변이 존재할 수 있는 심부 백질 영역.

    네 조건의 교집합이다.
      (1) 젊은 대조군에서 백질일 확률 >= p_wm_min 이고 회백질일 확률 <= p_gm_max
          -> 시상, 기저핵 같은 심부 회백질과 피질을 배제
      (2) 이 피험자 자신의 백질을 형태학적으로 닫은 영역
          -> FAST 가 병변을 GM 으로 잘못 돌려도 회수하고, 정합 오차로 엉뚱한 데
             떨어진 사전확률 영역은 잘라낸다
      (3) 이 피험자의 뇌실에서 erode_ventricle_mm 바깥, 그 밖의 CSF 에서
          erode_csf_mm 바깥 -> 뇌척수액 경계의 부분용적 복셀 배제
      (4) 뇌 표면에서 exclude_cortex_mm 안쪽          -> 피질 배제

    반환: (territory, ventricles, dist_to_ventricle_mm)
    """
    brain = seg > 0
    vent = ventricle_mask(seg, voxel_mm)

    if vent.any():
        dist_vent = ndi.distance_transform_edt(~vent, sampling=voxel_mm).astype(np.float32)
    else:
        dist_vent = np.full(seg.shape, 1e3, dtype=np.float32)

    depth = ndi.distance_transform_edt(brain, sampling=voxel_mm)

    if is_anisotropic(voxel_mm):
        wm_closed = ndi.binary_closing(seg == WM, structure=ball(wm_closing_mm, voxel_mm))
    else:
        iters = max(1, int(round(wm_closing_mm / float(min(voxel_mm)))))
        wm_closed = ndi.binary_closing(seg == WM, structure=ST, iterations=iters)

    if fill_holes_2d:
        # 슬라이스별 구멍 메움. 병변이 T1 조직분할에서 GM/CSF 로 빠져나가
        # 백질 안에 구멍으로 남는 것을 회수한다. 3D 가 아니라 2D 인 이유는
        # 뇌실에 닿은 병변도 회수하기 위해서다 (3D 로는 구멍이 아니다).
        for k in range(wm_closed.shape[2]):
            wm_closed[:, :, k] = ndi.binary_fill_holes(wm_closed[:, :, k])

    csf_other = (seg == CSF) & (~vent)
    if csf_other.any():
        dist_csf = ndi.distance_transform_edt(~csf_other, sampling=voxel_mm)
    else:
        dist_csf = np.full(seg.shape, 1e3, dtype=np.float32)

    if priors is None:
        # 공통 아틀라스 공간이 없는 데이터(WMH 챌린지)에서는 집단 사전확률을 쓸 수 없다.
        # 사전확률의 역할은 T1 에서 심부 회백질(시상, 기저핵)이 어둡게 보여 병변으로
        # 오인되는 것을 막는 것이었다. FLAIR 에서는 심부 회백질이 밝지 않으므로
        # 이 조건을 빼도 같은 문제가 생기지 않는다.
        terr = brain & wm_closed
    else:
        terr = (priors["p_wm"] >= p_wm_min) & (priors["p_gm"] <= p_gm_max) & brain & wm_closed
    terr &= dist_vent > erode_ventricle_mm
    terr &= dist_csf > erode_csf_mm
    terr &= depth > exclude_cortex_mm
    terr &= ~vent

    terr = ndi.binary_opening(terr, structure=ST, iterations=1)
    return terr, vent, dist_vent


# --------------------------------------------------------------------------
# 4. 강도 정규화
# --------------------------------------------------------------------------
def histogram_mode(v: np.ndarray, bins: int = 256, smooth: float = 2.0) -> float:
    """강건한 최빈값(조직 피크). 중앙값과 달리 꼬리에 끌려가지 않는다."""
    v = v[np.isfinite(v)]
    if v.size < 50:
        return float(np.median(v)) if v.size else 0.0
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return float(np.median(v))
    h, e = np.histogram(v, bins=bins, range=(lo, hi))
    h = ndi.gaussian_filter1d(h.astype(np.float64), smooth)
    c = 0.5 * (e[1:] + e[:-1])
    return float(c[int(np.argmax(h))])


def tissue_anchors(img: np.ndarray, seg: np.ndarray, territory: np.ndarray,
                   voxel_mm=(1, 1, 1)) -> dict:
    """GM 피크와 NAWM(정상으로 보이는 백질) 피크.

    두 조직 피크로 강도를 앵커링하면 스캐너, 시퀀스 게인에 따른 전역 배율과
    오프셋이 자동으로 상쇄된다. (1학기 CDT 의 divide+CLAHE 조명 보정과 같은 발상)
    """
    brain = seg > 0
    depth = ndi.distance_transform_edt(brain, sampling=voxel_mm)
    wm_ref = territory & (seg == WM)
    if wm_ref.sum() < 1000:
        wm_ref = territory
    gm_ref = (seg == GM) & (depth > 1.0)
    wm_peak = histogram_mode(img[wm_ref])
    gm_peak = histogram_mode(img[gm_ref]) if gm_ref.sum() > 1000 else wm_peak * 0.6
    return {"wm_peak": wm_peak, "gm_peak": gm_peak,
            "wm_ref_voxels": int(wm_ref.sum()), "gm_ref_voxels": int(gm_ref.sum())}


def robust_sigma_upper(v: np.ndarray, peak: float) -> float:
    """정상쪽(밝은쪽) 절반만으로 추정한 산포.

    병변은 어두운 꼬리에만 있으므로, 위쪽 절반으로 추정하면 병변이 많은 뇌에서
    sigma 가 부풀어 병변이 묻히는 문제를 피할 수 있다.
    """
    up = v[v > peak]
    if up.size < 50:
        return float(np.std(v)) or 1.0
    s = 1.4826 * float(np.median(up - peak))
    return s if s > 1e-6 else (float(np.std(v)) or 1.0)


def robust_sigma_lower(v: np.ndarray, peak: float) -> float:
    lo = v[v < peak]
    if lo.size < 50:
        return float(np.std(v)) or 1.0
    s = 1.4826 * float(np.median(peak - lo))
    return s if s > 1e-6 else (float(np.std(v)) or 1.0)


def masked_smooth(x: np.ndarray, mask: np.ndarray, fwhm_mm: float,
                  voxel_mm=(1, 1, 1)) -> np.ndarray:
    """마스크 밖 값이 새어 들어오지 않는 가우시안 평활(normalized convolution).

    아핀 정합만 된 데이터라 조직 경계가 피험자마다 1~2mm 어긋난다. 그대로 두면
    경계선이 통째로 '이상'으로 잡히므로, 점수를 살짝 뭉개 얇은 경계 불일치는 지우고
    덩어리진 병변만 남긴다.
    """
    if fwhm_mm <= 0:
        return x
    sigma = [fwhm_mm / 2.3548 / v for v in voxel_mm]
    m = mask.astype(np.float32)
    num = ndi.gaussian_filter(np.where(mask, x, 0).astype(np.float32), sigma)
    den = ndi.gaussian_filter(m, sigma)
    out = np.zeros_like(x, dtype=np.float32)
    ok = den > 1e-3
    out[ok] = num[ok] / den[ok]
    return out


def lesion_score(img: np.ndarray, seg: np.ndarray, territory: np.ndarray,
                 cfg, voxel_mm=(1, 1, 1)):
    """병변다움 점수. 클수록 병변다움. 모달리티 차이를 여기서 전부 흡수한다.

    T1 (tissue_anchor):
        score = (WM피크 - I) / (WM피크 - GM피크)
        0 = 정상 백질, 1 = 회백질 수준까지 어두워짐. 물리적으로 해석 가능한 눈금.
    FLAIR (nawm_z_upper):
        score = (I - NAWM피크) / sigma_upper
        정상 백질 대비 몇 sigma 밝은가.
    """
    a = tissue_anchors(img, seg, territory, voxel_mm)
    if cfg.norm == "tissue_anchor":
        gap = a["wm_peak"] - a["gm_peak"]
        if abs(gap) < 1e-6:
            gap = 1.0
        score = (a["wm_peak"] - img) / gap
        if cfg.polarity == "bright":
            score = -score
        a["scale"] = float(gap)
        a["unit"] = "GM-WM contrast fraction"
    elif cfg.norm in ("nawm_z_upper", "nawm_z_lower"):
        ref = territory & (seg == WM)
        if ref.sum() < 1000:
            ref = territory
        if cfg.norm == "nawm_z_lower":
            sigma = robust_sigma_lower(img[ref], a["wm_peak"])
        else:
            sigma = robust_sigma_upper(img[ref], a["wm_peak"])
        score = (img - a["wm_peak"]) / sigma
        if cfg.polarity == "dark":
            score = -score
        a["scale"] = float(sigma)
        a["unit"] = "robust sigma (%s-half)" % cfg.norm.rsplit("_", 1)[1]
    elif cfg.norm == "fixed_ref":
        if cfg.ref_ratio <= 0 or cfg.ref_sigma <= 0 or a["gm_peak"] <= 0:
            raise ValueError("fixed_ref 에는 ref_ratio, ref_sigma 가 필요합니다")
        score = (img / a["gm_peak"] - cfg.ref_ratio) / cfg.ref_sigma
        a["scale"] = float(cfg.ref_sigma * a["gm_peak"])
        a["unit"] = "fixed reference sigma (GM-normalized)"
    else:
        raise ValueError(cfg.norm)

    score = score.astype(np.float32)
    fwhm = getattr(cfg, "score_smooth_mm", 0.0)
    if fwhm > 0:
        score = masked_smooth(score, seg > 0, fwhm, voxel_mm)
    return score, a


# --------------------------------------------------------------------------
# 5. 정상 기준 지도 (normative map)
# --------------------------------------------------------------------------
#
# 왜 필요한가
# -----------
# T1 에서는 시상, 기저핵 같은 심부 회백질이 정상인데도 백질보다 어둡다.
# FAST 는 이들을 종종 WM 으로 라벨링하기 때문에, 조직 사전확률만으로는 걸러지지 않는다.
# (실제로 19세 대조군에서 피각, 미상핵 윤곽이 그대로 "병변"으로 검출되었다.)
#
# 해결: 젊은 건강 대조군에서 **같은 복셀의 정상 점수 분포**를 미리 구해두고,
#       피험자의 점수를 그 분포 대비 편차로 바꾼다.
#         dev(x) = (score_subject(x) - mu_young(x)) / sigma_young(x)
#       심부 회백질은 젊은 대조군에서도 점수가 높으므로 편차가 0 에 가깝고,
#       진짜 병변만 큰 편차로 남는다. (w-score / normative modeling 과 같은 발상)
#
def build_normative(root: str, cfg, priors: dict, cache: str | None = None,
                    max_age: float = 45.0) -> dict:
    """대조군 점수의 합/제곱합만 저장한다(메모리 절약).

    개별 점수 볼륨을 전부 들고 있지 않아도, 합과 제곱합만 있으면
    leave-one-out 평균, 표준편차를 정확히 복원할 수 있다.
    """
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}

    sids = young_control_ids(root, max_age)
    ssum = ssq = cov = None
    for sid in sids:
        s = load_subject(root, sid)
        terr, _, _ = wm_territory(s.seg, priors, s.voxel_mm,
                                  p_wm_min=cfg.p_wm_min, p_gm_max=cfg.p_gm_max,
                                  wm_closing_mm=cfg.wm_closing_mm,
                                  erode_ventricle_mm=cfg.erode_ventricle_mm,
                                  erode_csf_mm=cfg.erode_csf_mm,
                                  exclude_cortex_mm=cfg.exclude_cortex_mm)
        sc, _ = lesion_score(s.t1, s.seg, terr, cfg, s.voxel_mm)
        sc = sc.astype(np.float32)
        if ssum is None:
            ssum = np.zeros_like(sc); ssq = np.zeros_like(sc)
            cov = np.zeros(sc.shape, dtype=np.float32)
        ssum += sc
        ssq += sc * sc
        cov += terr.astype(np.float32)
        del sc, terr, s

    n = float(len(sids))
    mu = ssum / n
    var = np.maximum(ssq / n - mu * mu, 0.0)
    out = {"sum": ssum, "sumsq": ssq, "n": np.array(len(sids)),
           "mu": mu.astype(np.float32), "sd": np.sqrt(var).astype(np.float32),
           "cover": (cov / n).astype(np.float32), "sids": np.array(sids)}
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **out)
    return out


def normative_deviation(score: np.ndarray, normative: dict, floor: float = 0.06,
                        leave_out_score: np.ndarray | None = None) -> np.ndarray:
    """정상 기준 지도 대비 편차(sigma 단위).

    leave_out_score 를 주면(= 이 피험자가 대조군의 일원인 경우) 그 사람을 빼고
    평균, 표준편차를 다시 계산한다. 대조군을 평가할 때 자기 자신이 기준에 포함되어
    생기는 낙관 편향을 없애기 위한 것이다.
    """
    n = float(normative["n"])
    if leave_out_score is None:
        mu, sd = normative["mu"], normative["sd"]
    else:
        x = leave_out_score.astype(np.float32)
        m = n - 1.0
        mu = (normative["sum"] - x) / m
        var = np.maximum((normative["sumsq"] - x * x) / m - mu * mu, 0.0)
        sd = np.sqrt(var)
    sd = np.maximum(sd, floor)
    return ((score - mu) / sd).astype(np.float32)
