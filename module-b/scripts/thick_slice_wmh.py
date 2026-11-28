#!/usr/bin/env python3
"""슬라이스 두께 강건성: WMH 챌린지 FLAIR(~3 mm)를 6 mm 로 두껍게 만들어 다시 평가한다.

왜 하나
-------
OASIS-3 FLAIR 는 2D 5 mm(Biograph mMR) / 6 mm 간격(TrioTim)이다. 챌린지는 ~3 mm.
OASIS-3 에는 정답이 없어서 '두꺼운 슬라이스에서 우리 방법이 얼마나 맞는가'를
거기서 직접 잴 수 없다. 대신 정답이 있는 챌린지 영상을 OASIS-3 처럼 두껍게 만든 뒤
  (1) Dice 가 얼마나 떨어지는가
  (2) 3 mm 에서 고른 임계값(5.0/3.0)이 6 mm 에서도 최적 근처인가
  (3) 부피(mL) 측정은 원래 3 mm 정답 부피를 얼마나 따라가는가 (임상 분석에 쓰는 건 부피다)
를 잰다.

두껍게 만드는 법: 이웃한 두 슬라이스(k, k+1)를 평균 -> 6 mm 한 장 (부분용적 모사).
  FLAIR, T1 : 평균
  조직분할 : 두 장 중 다수결(동률이면 첫 장)
  뇌 마스크: 평균 >= 0.5
  정답     : 병변 비율 >= 0.5 를 병변으로, 라벨 2(평가 제외)는 한 장이라도 있으면 제외

  python3 scripts/thick_slice_wmh.py            # 60명, 작동점 + 격자 탐색
  python3 scripts/thick_slice_wmh.py 0:20       # 나눠서
  python3 scripts/thick_slice_summary.py        # 요약 -> out/thick_slice_summary.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wmh import io_wmh as io                          # noqa: E402
from wmh import preprocess as pre                     # noqa: E402
from wmh import segment as seg_mod                    # noqa: E402
from wmh.config import Config                         # noqa: E402
import eval_wmh as E                                      # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
GROWS = [2.0, 2.5, 3.0, 3.5]


def thicken(a, how):
    n = a.shape[2] // 2 * 2
    x, y = a[:, :, 0:n:2], a[:, :, 1:n:2]
    if how == "mean":
        return 0.5 * (x.astype(np.float32) + y.astype(np.float32))
    if how == "label":                   # 다수결: 두 장뿐이라 같으면 그 값, 다르면 첫 장
        return x.copy()
    if how == "any":
        return x | y
    raise ValueError(how)


def evaluate(s, cfg, vox):
    terr, _, dist = pre.wm_territory(
        s["seg"], None, vox, p_wm_min=cfg.p_wm_min, p_gm_max=cfg.p_gm_max,
        wm_closing_mm=cfg.wm_closing_mm, erode_ventricle_mm=cfg.erode_ventricle_mm,
        erode_csf_mm=cfg.erode_csf_mm, exclude_cortex_mm=cfg.exclude_cortex_mm,
        fill_holes_2d=cfg.fill_holes_2d)
    score, _ = pre.lesion_score(s["flair"], s["seg"], terr, cfg, vox)
    out = {}
    for st in SEEDS:
        for gt_ in GROWS:
            if gt_ > st:
                continue
            m = seg_mod.cleanup(seg_mod.hysteresis_grow(score, terr, st, gt_, cfg.max_t),
                                vox, cfg.min_lesion_mm3) & s["eval"]
            g = s["gt"]
            den = m.sum() + g.sum()
            out[(st, gt_)] = (float(2 * (m & g).sum() / den) if den else np.nan,
                              float(m.sum() * np.prod(vox) / 1000.0))
    cov = float((terr & s["gt"]).sum() / max(s["gt"].sum(), 1))
    return out, cov


def main():
    root = None
    for c in [os.path.join(os.path.dirname(HERE), "wmh_challenge")]:
        if os.path.isdir(os.path.join(c, "training")):
            root = c
    cfg = Config.for_modality("flair")
    recs = io.list_subjects(root)
    part = ""
    if len(sys.argv) > 1 and ":" in sys.argv[1]:       # 한 번에 다 못 돌릴 때: 0:20, 20:40 ...
        a, b = (int(x) for x in sys.argv[1].split(":"))
        recs, part = recs[a:b], f"_{a:02d}_{b:02d}"
    rows = []
    for rec in recs:
        s = E.load(root, rec, "auto")
        if s is None:
            continue
        vox3 = s.voxel_mm
        native = dict(flair=s.flair, seg=s.seg, gt=s.gt & s.eval_mask, eval=s.eval_mask)
        g_ml3 = float((s.gt & s.eval_mask).sum() * np.prod(vox3) / 1000.0)
        frac = thicken(s.gt.astype(np.float32), "mean")
        oth = thicken(s.other, "any")
        seg6 = thicken(s.seg, "label")
        seg6[thicken(s.brain.astype(np.float32), "mean") < 0.5] = 0
        thick = dict(flair=thicken(s.flair, "mean"), seg=seg6,
                     gt=(frac >= 0.5) & ~oth, eval=~oth)
        vox6 = (vox3[0], vox3[1], vox3[2] * 2)
        r3, c3 = evaluate(native, cfg, vox3)
        r6, c6 = evaluate(thick, cfg, vox6)
        g_ml6 = float(thick["gt"].sum() * np.prod(vox6) / 1000.0)
        rows.append(dict(rel=s.meta["rel"], site=s.site, gt_ml3=g_ml3, gt_ml6=g_ml6,
                         cov3=c3, cov6=c6,
                         r3={f"{k[0]}/{k[1]}": v for k, v in r3.items()},
                         r6={f"{k[0]}/{k[1]}": v for k, v in r6.items()}))
        op = "5.0/3.0"
        print(f"  {s.meta['rel']:22s} Dice 3mm {rows[-1]['r3'][op][0]:.3f}  6mm "
              f"{rows[-1]['r6'][op][0]:.3f}   부피 정답 {g_ml3:5.1f}  6mm측정 "
              f"{rows[-1]['r6'][op][1]:5.1f}", flush=True)

    dest = os.path.join(HERE, "out", "thick_slice", f"raw{part}.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(rows, open(dest, "w"), ensure_ascii=False)
    print("->", dest)


if __name__ == "__main__":
    main()
