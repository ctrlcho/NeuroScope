from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import stats

from .config import Config
from .io_oasis3 import WM_PLAUSIBLE, pick_seg, scanner_of, slice_mm
from .paths import NORM_PATH, REF_PATH
from .pipeline import run
from .prep import prepare

VERSION = "0.4"


def sidecar(path: str) -> dict:
    base = path[:-7] if path.endswith(".nii.gz") else os.path.splitext(path)[0]
    p = base + ".json"
    if not os.path.exists(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def normative(volume_ml: float, age: float | None, sex_m: int | None, icv_cm3: float | None,
              scanner: str, norm: dict) -> dict:
    m = norm["lesion_volume_ml"]
    lo, hi = norm["age_range"]
    out = {"z": None, "percentile": None, "expected": None,
           "reference": f"{norm['reference']} {lo}~{hi}세, n={norm['n_cn']}", "age_in_range": None}
    x = {"age": age, "sexM": sex_m, "icv_cm3": icv_cm3}
    x.update({c: float(scanner == c.split(":", 1)[1]) for c in m["cols"] if c.startswith("scanner:")})
    if any(x[c] is None for c in m["cols"]):
        return out
    pred = m["coef"][0] + sum(b * x[c] for b, c in zip(m["coef"][1:], m["cols"]))
    z = (np.log(volume_ml + m["eps"]) - pred) / m.get("sd_by_scanner", {}).get(scanner, m["sd"])
    out.update(z=float(z), percentile=float(stats.norm.cdf(z) * 100),
               expected=float(np.exp(pred) - m["eps"]), age_in_range=bool(lo <= age <= hi))
    return out


NORM_FLAG_PREFIXES = ("정상 기준표에 없는 장비", "정상 대비 z 계산 불가", "나이 ")


def norm_flags(nrm: dict, scanner: str, age: float | None, norm: dict) -> list:
    flags = []
    if scanner not in norm["scanners"]:
        flags.append(f"정상 기준표에 없는 장비({scanner}), {norm['scanner_base']} 기준으로 z 계산")
    if nrm["z"] is None:
        flags.append("정상 대비 z 계산 불가 (나이, 성별, 두개내 부피 필요)")
    elif not nrm["age_in_range"]:
        flags.append(f"나이 {age}세는 기준표 범위({norm['age_range'][0]}~{norm['age_range'][1]}세) 밖")
    return flags


def renormalize(rep: dict, norm: dict | None = None) -> dict:
    norm = norm or json.load(open(NORM_PATH, encoding="utf-8"))
    s, scanner = rep["subject"], rep["input"]["scanner"]
    sex_m = None if s["sex"] is None else int(str(s["sex"]).upper().startswith("M"))
    rep["normative"] = normative(rep["wmh"]["lesion_volume_ml"], s["age"], sex_m, s["icv_cm3"], scanner, norm)
    rep["qc"]["flags"] = ([f for f in rep["qc"]["flags"] if not f.startswith(NORM_FLAG_PREFIXES)]
                          + norm_flags(rep["normative"], scanner, s["age"], norm))
    return rep


def save_mask(mask: np.ndarray, dist_vent: np.ndarray, pv_mm: float, flair_path: str, dest: str) -> None:
    import nibabel as nib
    lab = np.zeros(mask.shape, np.uint8)
    lab[mask & (dist_vent <= pv_mm)] = 1
    lab[mask & (dist_vent > pv_mm)] = 2
    nib.save(nib.Nifti1Image(lab, nib.load(flair_path).affine), dest)


def analyze(flair: str, t1: str, age: float | None = None, sex: str | None = None,
            icv_cm3: float | None = None, ventricle_mask: str | None = None,
            out_dir: str | None = None) -> dict:
    t0 = time.time()
    meta = sidecar(flair)
    scanner = scanner_of(meta)
    p = prepare(t1, flair, ventricle_mask)
    zooms = tuple(float(v) for v in p["zooms"])
    sl = slice_mm(meta)
    if sl != sl:
        sl = max(zooms)
    seg, seg_used = pick_seg(p)
    flags = []

    refs = json.load(open(REF_PATH, encoding="utf-8"))
    ref = refs.get(scanner)
    if ref is None:
        ref = refs["_pooled"]
        flags.append(f"장비({scanner})별 기준이 없어 전체 기준을 씀")
    cfg = Config.for_fixed_ref(ref["ratio"], ref["sigma"], sl)

    vent = p["ventricles"]
    if ventricle_mask is not None and (vent is None or not vent.any()):
        flags.append("모듈 C 뇌실 마스크가 FLAIR 위에서 비어 있어 모듈 B 자체 뇌실을 씀")
        vent = None
    res = run(p["flair_n4"], seg, None, cfg, zooms, ventricles=vent)
    st = res.stats

    wm_ml = p["a_wm"] if seg_used.startswith("atropos") else p["g_wm"]
    usable = WM_PLAUSIBLE[0] <= wm_ml <= WM_PLAUSIBLE[1]
    if not usable:
        flags.append(f"조직분할 실패 의심 (백질 {wm_ml:.0f} mL)")

    sex_m = None if sex is None else int(str(sex).upper().startswith("M"))
    norm = json.load(open(NORM_PATH, encoding="utf-8"))
    nrm = normative(st["lesion_volume_ml"], age, sex_m, icv_cm3, scanner, norm)
    flags += norm_flags(nrm, scanner, age, norm)

    rep = {"module": "B_wmh", "version": VERSION,
           "input": {"flair": os.path.basename(flair), "t1": os.path.basename(t1),
                     "scanner": scanner, "slice_mm": sl, "voxel_mm": list(zooms)},
           "subject": {"age": age, "sex": sex, "icv_cm3": icv_cm3},
           "wmh": {"lesion_volume_ml": st["lesion_volume_ml"], "pv_volume_ml": st["pv_volume_ml"],
                   "deep_volume_ml": st["deep_volume_ml"], "lesion_count": st["lesion_count"],
                   "largest_lesion_ml": st["largest_lesion_ml"],
                   "periventricular_mm": cfg.periventricular_mm,
                   "ventricle_source": "module_c" if vent is not None else "module_b"},
           "reference_only": {"lesion_load_pct": st["lesion_load_pct"],
                              "territory_volume_ml": st["territory_volume_ml"]},
           "normative": nrm,
           "qc": {"usable": bool(usable), "flags": flags, "seg_used": seg_used,
                  "wm_ml": float(wm_ml), "reg_mi": float(p["reg_mi"])},
           "runtime_s": None}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        save_mask(res.mask, res.dist_vent, cfg.periventricular_mm, flair,
                  os.path.join(out_dir, "wmh_mask.nii.gz"))
        rep["mask"] = "wmh_mask.nii.gz"
    rep["runtime_s"] = round(time.time() - t0, 1)
    if out_dir:
        json.dump(rep, open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    return rep
