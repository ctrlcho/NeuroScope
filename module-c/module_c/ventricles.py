"""
모듈 C 핵심 로직: 스컬스트리핑된 T1 뇌 영상에서 측뇌실을 찾고 부피와 Evans Index를 잰다.

입력은 HD-BET이 출력한 뇌 영상(뇌 밖은 0)이다. 영상 방향은 affine으로 판단하므로 축 순서에 의존하지 않는다.
"""
from dataclasses import dataclass, asdict

import numpy as np
import nibabel as nib
from scipy import ndimage
from sklearn.mixture import GaussianMixture


@dataclass
class DetectParams:
    csf_prob: float = 0.5        # GMM에서 CSF일 확률이 이 값보다 크면 CSF 후보
    deep_mm: float = 30.0        # 씨앗: 뇌 표면에서 이 깊이보다 깊은 CSF
    margin_mm: float = 19.0      # 1단계 확장: 표면에서 이 거리 이내로는 넓히지 않음
    open_iter: int = 2           # 가는 연결 통로를 끊는 열림 연산 횟수
    midline_mm: float = 30.0     # 씨앗 덩어리 중심이 좌우 중심선에서 이 거리 이내
    min_seed_ml: float = 0.3     # 씨앗 덩어리 최소 부피
    below_center_mm: float = 15.0  # 씨앗 덩어리 중심이 뇌 중심보다 이만큼 이상 아래면 제외(뇌저부 수조)
    grow_margin_mm: float = 0.0  # 2단계 확장: 표면에서 이 거리까지 허용 (0이면 2단계 생략)
    grow_steps: int = 0          # 2단계 확장 최대 복셀 수
    gmm_seed: int = 0


@dataclass
class QCThresholds:
    small_ventricle_ml: float = 20.0
    evans_low: float = 0.18
    evans_high: float = 0.45
    asymmetry: float = 0.4
    detached_fraction: float = 0.05
    brain_mask_ml_low: float = 850.0
    brain_mask_ml_high: float = 1900.0


def anatomical_axes(img):
    codes = nib.aff2axcodes(img.affine)
    s_axis = codes.index("S") if "S" in codes else codes.index("I")
    lr_axis = codes.index("L") if "L" in codes else codes.index("R")
    ap_axis = codes.index("A") if "A" in codes else codes.index("P")
    return {
        "s": s_axis, "lr": lr_axis, "ap": ap_axis,
        "superior_is_increasing": codes[s_axis] == "S",
        "anterior_is_increasing": codes[ap_axis] == "A",
    }


def largest_component(mask):
    labeled, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    return labeled == (int(np.argmax(sizes)) + 1)


def build_brain_mask(brain):
    mask = largest_component(brain > 0)
    return ndimage.binary_fill_holes(mask)


def csf_probability(brain, mask, seed=0):
    vals = brain[mask].reshape(-1, 1)
    rng = np.random.default_rng(seed)
    sub = vals[rng.choice(len(vals), size=min(200_000, len(vals)), replace=False)]
    gmm = GaussianMixture(n_components=3, random_state=seed).fit(sub)
    csf_class = int(np.argmin(gmm.means_.ravel()))
    p = np.zeros(brain.shape, dtype=np.float32)
    p[mask] = gmm.predict_proba(vals)[:, csf_class]
    return p


def detect_ventricles(brain, mask, zooms, axes, params=None):
    """뇌실 탐지 v2. 반환: (뇌실 마스크, 정보 dict)"""
    params = params or DetectParams()
    s_axis, lr_axis = axes["s"], axes["lr"]
    sign_s = 1.0 if axes["superior_is_increasing"] else -1.0

    csf = csf_probability(brain, mask, params.gmm_seed) > params.csf_prob
    dist = ndimage.distance_transform_edt(mask, sampling=zooms)
    voxel_ml = float(np.prod(zooms)) / 1000.0
    mask_com = np.array(ndimage.center_of_mass(mask))
    st = ndimage.generate_binary_structure(3, 1)
    csf_open = ndimage.binary_opening(csf, structure=st, iterations=params.open_iter) if params.open_iter else csf

    # 뇌실이 작아 깊은 곳에 씨앗이 없으면 기준을 단계적으로 낮춰 재시도
    tiers = [(params.deep_mm, params.margin_mm),
             (params.deep_mm - 6, params.margin_mm - 4),
             (params.deep_mm - 12, params.margin_mm - 9)]
    for tier, (deep, margin) in enumerate(tiers):
        seeds = csf & (dist > deep)
        labeled, n = ndimage.label(seeds)
        if n == 0:
            continue
        idx = range(1, n + 1)
        sizes = ndimage.sum(seeds, labeled, idx) * voxel_ml
        coms = np.array(ndimage.center_of_mass(seeds, labeled, idx))
        lr_off = np.abs(coms[:, lr_axis] - mask_com[lr_axis]) * zooms[lr_axis]
        s_off = sign_s * (coms[:, s_axis] - mask_com[s_axis]) * zooms[s_axis]
        keep = np.where((sizes >= params.min_seed_ml) & (lr_off < params.midline_mm)
                        & (s_off > -params.below_center_mm))[0] + 1
        if len(keep) == 0:
            continue
        allowed = csf_open & (dist > margin)
        kept = np.isin(labeled, keep) & allowed
        if not kept.any():
            continue
        vent = ndimage.binary_propagation(kept, mask=allowed)

        if params.grow_steps > 0:
            # 2단계: 1단계 결과 주변으로만 제한적으로 넓혀 표면 쪽에서 잘린 뇌실 끝부분을 복원
            allowed2 = (csf & (dist > params.grow_margin_mm)) | vent
            for _ in range(params.grow_steps):
                grown = ndimage.binary_dilation(vent, structure=st) & allowed2
                if grown.sum() == vent.sum():
                    break
                vent = grown
        return vent, {"seed_tier": tier, "deep_mm_used": deep, "margin_mm_used": margin}
    return np.zeros_like(csf), {"seed_tier": None, "deep_mm_used": None, "margin_mm_used": None}


def _extent(idx):
    return 0 if len(idx) == 0 else int(idx.max() - idx.min() + 1)


def evans_index(vent, mask, axes):
    """
    Evans Index = 앞뿔(frontal horn) 최대 좌우 폭 / 같은 단면의 뇌 마스크 최대 좌우 폭.
    앞뿔: 뇌실 앞뒤 중심보다 앞쪽. 단면 탐색은 뇌실 높이 중심보다 위쪽으로 제한한다
    (아래쪽에는 옆으로 벌어진 측두각이 있어 폭이 과대 측정되기 때문).
    """
    if not vent.any():
        return {"evans_index": float("nan"), "evans_slice": None, "frontal_width_vox": 0, "brain_width_vox": 0}
    s_axis, lr_axis, ap_axis = axes["s"], axes["lr"], axes["ap"]
    coords = np.nonzero(vent)
    ap_center, s_center = coords[ap_axis].mean(), coords[s_axis].mean()

    ap_idx = np.arange(vent.shape[ap_axis])
    front = ap_idx > ap_center if axes["anterior_is_increasing"] else ap_idx < ap_center
    shape = [1, 1, 1]
    shape[ap_axis] = -1
    frontal = vent & front.reshape(shape)

    if axes["superior_is_increasing"]:
        s_range = range(int(np.floor(s_center)), vent.shape[s_axis])
    else:
        s_range = range(0, int(np.ceil(s_center)) + 1)

    rem = [a for a in range(3) if a != s_axis]
    lr_pos = rem.index(lr_axis)
    best = (0, 0, None)
    for s in s_range:
        sl = [slice(None)] * 3
        sl[s_axis] = s
        sl = tuple(sl)
        f2d = frontal[sl]
        if not f2d.any():
            continue
        width = _extent(np.where(f2d.any(axis=1 - lr_pos))[0])
        if width > best[0]:
            best = (width, _extent(np.where(mask[sl].any(axis=1 - lr_pos))[0]), s)
    width, brain_width, s = best
    ei = width / brain_width if brain_width else float("nan")
    return {"evans_index": float(ei), "evans_slice": s, "frontal_width_vox": width, "brain_width_vox": brain_width}


def lateral_volumes(vent, mask, axes, voxel_ml):
    lr_axis = axes["lr"]
    mid = ndimage.center_of_mass(mask)[lr_axis]
    idx = np.arange(vent.shape[lr_axis])
    shape = [1, 1, 1]
    shape[lr_axis] = -1
    side_a = vent & (idx < mid).reshape(shape)
    a, b = side_a.sum() * voxel_ml, (vent.sum() - side_a.sum()) * voxel_ml
    asym = abs(a - b) / (a + b) if (a + b) > 0 else float("nan")
    return float(a), float(b), float(asym)


def detached_fraction(vent):
    """가장 큰 두 덩어리(좌/우 측뇌실)를 제외한 나머지 조각이 전체에서 차지하는 비율."""
    labeled, n = ndimage.label(vent, structure=np.ones((3, 3, 3)))
    if n <= 2:
        return 0.0
    sizes = np.sort(ndimage.sum(vent, labeled, range(1, n + 1)))[::-1]
    return float(sizes[2:].sum() / sizes.sum())


def qc_flags(m, info, thr=None):
    thr = thr or QCThresholds()
    flags = []
    if m["ventricle_volume_ml"] == 0:
        flags.append("no_ventricle_found")
    if info.get("seed_tier") not in (0, None):
        flags.append("seed_fallback_used")
    if 0 < m["ventricle_volume_ml"] < thr.small_ventricle_ml:
        flags.append("small_ventricle")
    ei = m["evans_index"]
    if not np.isnan(ei) and (ei < thr.evans_low or ei > thr.evans_high):
        flags.append("evans_out_of_typical_range")
    if not np.isnan(m["lateral_asymmetry"]) and m["lateral_asymmetry"] > thr.asymmetry:
        flags.append("high_lr_asymmetry")
    if m["detached_fraction"] > thr.detached_fraction:
        flags.append("detached_parts")
    if not (thr.brain_mask_ml_low <= m["brain_mask_volume_ml"] <= thr.brain_mask_ml_high):
        flags.append("unusual_brain_mask_volume")
    return flags


def measure(brain_img, params=None, thr=None):
    """
    brain_img: HD-BET 출력 뇌 영상 (nibabel 이미지)
    반환: (측정값 dict, 뇌실 마스크, 뇌 마스크, 축 정보)
    """
    brain = np.asarray(brain_img.dataobj, dtype=np.float32).squeeze()
    zooms = tuple(float(z) for z in brain_img.header.get_zooms()[:3])
    voxel_ml = float(np.prod(zooms)) / 1000.0
    axes = anatomical_axes(brain_img)
    mask = build_brain_mask(brain)

    vent, info = detect_ventricles(brain, mask, zooms, axes, params)
    ev = evans_index(vent, mask, axes)
    side_a, side_b, asym = lateral_volumes(vent, mask, axes, voxel_ml)

    vol = float(vent.sum() * voxel_ml)
    mask_ml = float(mask.sum() * voxel_ml)
    m = {
        "ventricle_volume_ml": vol,
        "brain_mask_volume_ml": mask_ml,
        "ventricle_ratio_pct": 100.0 * vol / mask_ml if mask_ml else float("nan"),
        "evans_index": ev["evans_index"],
        "evans_enlarged": bool(ev["evans_index"] > 0.3) if not np.isnan(ev["evans_index"]) else None,
        "evans_slice": ev["evans_slice"],
        "ventricle_side_a_ml": side_a,
        "ventricle_side_b_ml": side_b,
        "lateral_asymmetry": asym,
        "detached_fraction": detached_fraction(vent),
        "seed_tier": info["seed_tier"],
        "voxel_size_mm": list(zooms),
    }
    m["qc_flags"] = qc_flags(m, info, thr)
    m["needs_review"] = len(m["qc_flags"]) > 0
    m["params"] = asdict(params or DetectParams())
    return m, vent, mask, axes
