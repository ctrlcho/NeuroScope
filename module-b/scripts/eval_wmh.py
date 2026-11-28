#!/usr/bin/env python3
"""WMH 챌린지 전문가 마스크 대비 Dice 평가 + 임계값 스윕.

OASIS-1 에서의 Dice 0.48 은 **제가 합성으로 심은 병변** 기준이었다.
여기서는 **사람 전문가가 그린 실제 병변** 기준이므로, 이 숫자가 논문에서
말하는 그 Dice 다.

  python3 scripts/eval_wmh.py                 # 기본 작동점으로 60명
  python3 scripts/eval_wmh.py --sweep         # (seed_t, grow_t) 격자 탐색
  python3 scripts/eval_wmh.py --n 12          # 앞 12명만 (빠른 확인)
  python3 scripts/eval_wmh.py --seg gmm       # 조직분할 방식 고정
"""
import argparse
import collections
import csv
import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import io_wmh as io                      # noqa: E402
from wmh import preprocess as pre                 # noqa: E402
from wmh import segment as seg_mod                # noqa: E402
from wmh.config import Config                     # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(os.environ.get("MODULEB_CACHE", os.path.expanduser("~/mb_cache")), "wmh")

# 조직분할이 무너진 피험자를 걸러내는 범위. 성인 백질은 대략 400-600 mL 이고,
# 템플릿 뇌 마스크가 관대해서 위로 조금 넉넉하게 잡았다.
WM_PLAUSIBLE = (200.0, 900.0)


def pick_seg(z, mode: str):
    """조직분할 선택. 'auto' 는 백질 부피가 그럴듯한 쪽을 쓴다.

    두 방식 모두 피험자에 따라 무너진다 (Atropos 는 k-means 초기화가,
    히스토그램 GMM 은 3mm 슬라이스 부분용적이 원인). 실패는 백질 부피가
    비현실적으로 작아지는 형태로 나타나므로 그것으로 판별한다.
    """
    lo, hi = WM_PLAUSIBLE
    a_ok = lo <= float(z["a_wm"]) <= hi
    g_ok = lo <= float(z["g_wm"]) <= hi
    if mode == "atropos":
        return z["seg_atropos"], "atropos"
    if mode == "gmm":
        return z["seg_gmm"], "gmm"
    if a_ok:
        return z["seg_atropos"], "atropos"
    if g_ok:
        return z["seg_gmm"], "gmm"
    return z["seg_atropos"], "atropos(둘 다 의심)"


def load(root, rec, seg_mode):
    site, sc, sid, d = rec
    rel = "/".join(x for x in (site, sc, sid) if x)
    k = os.path.join(CACHE, rel.replace("/", "__") + ".npz")
    if not os.path.exists(k):
        return None
    z = np.load(k)
    s = io.load_subject(d, stage="pre", tissue=False)
    seg, which = pick_seg(z, seg_mode)
    s.seg = np.asarray(seg)
    s.brain = np.asarray(z["brain"])
    s.meta["seg_used"] = which
    s.meta["rel"] = rel
    return s


SCORE_CACHE = os.path.join(CACHE, "score")


def sig(cfg) -> str:
    """점수, 영역을 결정하는 설정만 모아 캐시 키를 만든다 (임계값은 포함하지 않는다)."""
    k = ("sm%.1f_cl%.1f_ev%.1f_ec%.1f_cx%.1f_fh%d_%s"
         % (cfg.score_smooth_mm, cfg.wm_closing_mm, cfg.erode_ventricle_mm,
            cfg.erode_csf_mm, cfg.exclude_cortex_mm, int(cfg.fill_holes_2d), cfg.norm))
    if cfg.norm == "fixed_ref":
        k += "_%.4f_%.4f" % (cfg.ref_ratio, cfg.ref_sigma)
    return k


def site_reference(root: str, recs: list, seg_mode: str, cfg: Config) -> dict:
    f = os.path.join(CACHE, "anchors_lower.json")
    A = json.load(open(f)) if os.path.exists(f) else {}
    low = dataclasses.replace(cfg, norm="nawm_z_lower")
    for r in recs:
        s = load(root, r, seg_mode)
        if s is None or s.meta["rel"] in A:
            continue
        _, _, _, _, a = one(s, low)
        A[s.meta["rel"]] = dict(site=s.site, wm=a["wm_peak"], gm=a["gm_peak"], sig=a["scale"])
        json.dump(A, open(f, "w"))
    ref = {}
    for site in sorted({v["site"] for v in A.values()}):
        g = [v for v in A.values() if v["site"] == site]
        ref[site] = (float(np.median([v["wm"] / v["gm"] for v in g])),
                     float(np.median([v["sig"] / v["gm"] for v in g])))
    return ref


def one_cached(s, cfg):
    """영역과 점수는 임계값과 무관하므로 디스크에 캐시한다. 스윕이 수십 배 빨라진다."""
    d = os.path.join(SCORE_CACHE, sig(cfg))
    k = os.path.join(d, s.meta["rel"].replace("/", "__") + ".npz")
    if os.path.exists(k):
        z = np.load(k)
        return z["terr"], None, z["dist"], z["score"].astype(np.float32), {}
    terr, vent, dist, score, anch = one(s, cfg)
    os.makedirs(d, exist_ok=True)
    np.savez(k, terr=terr, dist=dist.astype(np.float16), score=score.astype(np.float16))
    return terr, vent, dist, score, anch


def one(s, cfg):
    terr, vent, dist = pre.wm_territory(
        s.seg, None, s.voxel_mm,
        p_wm_min=cfg.p_wm_min, p_gm_max=cfg.p_gm_max,
        wm_closing_mm=cfg.wm_closing_mm,
        erode_ventricle_mm=cfg.erode_ventricle_mm,
        erode_csf_mm=cfg.erode_csf_mm,
        exclude_cortex_mm=cfg.exclude_cortex_mm,
        fill_holes_2d=cfg.fill_holes_2d)
    score, anchors = pre.lesion_score(s.flair, s.seg, terr, cfg, s.voxel_mm)
    return terr, vent, dist, score, anchors


def dice(a, b):
    t = a.sum() + b.sum()
    return float("nan") if t == 0 else float(2.0 * np.logical_and(a, b).sum() / t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--hold", default="", help="이 사이트만 떼고 평가 (한 번에 한 폴드)")
    ap.add_argument("--mls", default="15,30")
    ap.add_argument("--loso", action="store_true",
                    help="사이트 하나를 떼고 나머지로 임계값을 고른 뒤 뗀 사이트에서 평가")
    ap.add_argument("--seeds", default="2.0,2.5,3.0,3.5,4.0")
    ap.add_argument("--grows", default="1.0,1.4,1.8,2.2,2.6")
    ap.add_argument("--smooth", type=float, default=None)
    ap.add_argument("--min_lesion", type=float, default=None)
    ap.add_argument("--seg", default="auto", choices=["auto", "atropos", "gmm"])
    ap.add_argument("--seed_t", type=float, default=None)
    ap.add_argument("--grow_t", type=float, default=None)
    ap.add_argument("--norm", default=None, choices=["nawm_z_upper", "nawm_z_lower", "fixed_ref"])
    ap.add_argument("--out", default=os.path.join(HERE, "out", "wmh_results.csv"))
    a = ap.parse_args()

    root = None
    for c in [os.path.join(os.path.dirname(HERE), "wmh_challenge")]:
        if os.path.isdir(os.path.join(c, "training")):
            root = c
            break
    if root is None:
        raise SystemExit("WMH 데이터를 찾지 못했습니다.")

    recs = io.list_subjects(root)
    if a.n:
        # 사이트가 골고루 섞이도록 번갈아 뽑는다
        by = collections.defaultdict(list)
        for r in recs:
            by[r[0]].append(r)
        recs = [r for grp in zip(*[by[k] for k in sorted(by)]) for r in grp][:a.n]

    kw = {}
    if a.seed_t is not None:
        kw["seed_t"] = a.seed_t
    if a.grow_t is not None:
        kw["grow_t"] = a.grow_t
    if a.smooth is not None:
        kw["score_smooth_mm"] = a.smooth
    if a.min_lesion is not None:
        kw["min_lesion_mm3"] = a.min_lesion
    if a.norm is not None:
        kw["norm"] = a.norm
    if a.norm == "fixed_ref":
        kw.setdefault("seed_t", 6.0)
        kw.setdefault("grow_t", 3.5)
    cfg = Config.for_modality("flair", **kw)

    # 점수는 임계값과 무관하므로 한 번만 계산해 재사용한다 (스윕이 수십 배 빨라진다)
    print(f"{len(recs)}명 점수 계산 중...", flush=True)
    site_ref = site_reference(root, recs, a.seg, cfg) if cfg.norm == "fixed_ref" else {}
    if site_ref:
        print("사이트별 기준 (NAWM/GM, sigma/GM):", site_ref)
    prepped = []
    for r in recs:
        s = load(root, r, a.seg)
        if s is None:
            print("  캐시 없음:", r[:3])
            continue
        c = cfg
        if site_ref:
            c = dataclasses.replace(cfg, ref_ratio=site_ref[s.site][0], ref_sigma=site_ref[s.site][1])
        terr, vent, dist, score, anch = one_cached(s, c)
        prepped.append((s, terr, vent, dist, score, anch))

    def run_at(st, gt, ml, items):
        """(seed_t, grow_t, min_lesion) 에서의 Dice 목록."""
        out = []
        for s, terr, vent, dist, score, anch in items:
            m = seg_mod.cleanup(seg_mod.hysteresis_grow(score, terr, st, gt, cfg.max_t),
                                s.voxel_mm, ml)
            ok = s.eval_mask
            m, g = m & ok, s.gt & ok
            out.append(dice(m, g))
        return out

    if a.loso:
        seeds = [float(x) for x in a.seeds.split(",")]
        grows = [float(x) for x in a.grows.split(",")]
        mls = [15.0, 30.0, 60.0]
        grid = [(st, gt, ml) for st in seeds for gt in grows for ml in mls if gt < st]
        sites = sorted({s.site for s, *_ in prepped})
        if a.hold:
            sites = [x for x in sites if x == a.hold]
        mls = [float(x) for x in a.mls.split(",")]
        grid = [(st, gt, ml) for st in seeds for gt in grows for ml in mls if gt < st]
        print("\n사이트 하나를 떼고(=본 적 없는 스캐너) 나머지 두 곳에서 임계값을 고른 뒤,\n"
              "뗀 사이트에서 평가합니다. 이게 일반화 성능입니다.\n")
        print(f"{'뗀 사이트':14s}{'고른 임계값':>22s}{'학습 Dice':>11s}{'뗀 곳 Dice':>12s}{'중앙':>8s}")
        held = []
        for site in sites:
            tr = [x for x in prepped if x[0].site != site]
            te = [x for x in prepped if x[0].site == site]
            best = max(grid, key=lambda c: np.nanmean(run_at(*c, tr)))
            dtr = np.nanmean(run_at(*best, tr))
            dte = run_at(*best, te)
            held += dte
            print(f"{site:14s}{f'seed {best[0]} grow {best[1]} min {best[2]:.0f}':>22s}"
                  f"{dtr:11.3f}{np.nanmean(dte):12.3f}{np.nanmedian(dte):8.3f}", flush=True)
        print(f"\n{'세 폴드 합친 held-out':22s} Dice 평균 {np.nanmean(held):.3f} "
              f"중앙 {np.nanmedian(held):.3f}  (n={len(held)})")
        allbest = max(grid, key=lambda c: np.nanmean(run_at(*c, prepped)))
        da = run_at(*allbest, prepped)
        print(f"{'전체로 튜닝(참고, 낙관적)':22s} Dice 평균 {np.nanmean(da):.3f} "
              f"중앙 {np.nanmedian(da):.3f}   seed {allbest[0]} grow {allbest[1]} min {allbest[2]:.0f}")
        return

    if a.sweep:
        seeds = [float(x) for x in a.seeds.split(",")]
        grows = [float(x) for x in a.grows.split(",")]
        grid = [(st, gt) for st in seeds for gt in grows if gt < st]
        print(f"\n{'seed_t':>7s}{'grow_t':>8s}{'Dice 평균':>11s}{'중앙':>8s}"
              f"{'정밀도':>8s}{'재현율':>8s}")
        best = None
        for st, gt in grid:
            ds, ps, rs = [], [], []
            for s, terr, vent, dist, score, anch in prepped:
                m = seg_mod.cleanup(seg_mod.hysteresis_grow(score, terr, st, gt, cfg.max_t),
                                    s.voxel_mm, cfg.min_lesion_mm3)
                ok = s.eval_mask
                m, g = m & ok, s.gt & ok
                ds.append(dice(m, g))
                p, r = 0.0, 0.0
                if m.sum():
                    p = float(np.logical_and(m, g).sum() / m.sum())
                if g.sum():
                    r = float(np.logical_and(m, g).sum() / g.sum())
                ps.append(p)
                rs.append(r)
            row = (st, gt, np.nanmean(ds), np.nanmedian(ds), np.mean(ps), np.mean(rs))
            print(f"{st:7.1f}{gt:8.1f}{row[2]:11.3f}{row[3]:8.3f}{row[4]:8.3f}{row[5]:8.3f}",
                  flush=True)
            if best is None or row[2] > best[2]:
                best = row
        print(f"\n최적: seed_t={best[0]} grow_t={best[1]} -> Dice 평균 {best[2]:.3f}")
        return

    rows = []
    for s, terr, vent, dist, score, anch in prepped:
        m = seg_mod.segment(score, terr, cfg, s.voxel_mm)
        ok = s.eval_mask
        mm, g = m & ok, s.gt & ok
        vox = s.voxel_volume_mm3
        inter = float(np.logical_and(mm, g).sum())
        rows.append(dict(
            rel=s.meta["rel"], site=s.site, seg_used=s.meta["seg_used"],
            dice=dice(mm, g),
            precision=(inter / mm.sum()) if mm.sum() else 0.0,
            recall=(inter / g.sum()) if g.sum() else 0.0,
            pred_ml=mm.sum() * vox / 1000.0, gt_ml=g.sum() * vox / 1000.0,
            territory_ml=terr.sum() * vox / 1000.0,
            gt_in_territory=float(np.logical_and(g, terr).sum() / max(g.sum(), 1)),
            other_ml=s.meta["other_ml"]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = collections.defaultdict(list)
    for r in rows:
        by[r["site"]].append(r)
    print(f"\n작동점 seed_t={cfg.seed_t} grow_t={cfg.grow_t} "
          f"min_lesion={cfg.min_lesion_mm3}mm3 smooth={cfg.score_smooth_mm}mm")
    print(f"\n{'site':12s}{'n':>3s}{'Dice':>8s}{'정밀도':>8s}{'재현율':>8s}"
          f"{'예측 mL':>9s}{'정답 mL':>9s}{'정답⊂영역':>10s}")
    for site in sorted(by):
        g = by[site]
        f = lambda k: np.nanmean([x[k] for x in g])   # noqa: E731
        print(f"{site:12s}{len(g):3d}{f('dice'):8.3f}{f('precision'):8.3f}{f('recall'):8.3f}"
              f"{f('pred_ml'):9.2f}{f('gt_ml'):9.2f}{f('gt_in_territory'):10.3f}")
    f = lambda k: np.nanmean([x[k] for x in rows])    # noqa: E731
    print(f"{'전체':11s}{len(rows):3d}{f('dice'):8.3f}{f('precision'):8.3f}{f('recall'):8.3f}"
          f"{f('pred_ml'):9.2f}{f('gt_ml'):9.2f}{f('gt_in_territory'):10.3f}")
    print(f"  Dice 중앙값 {np.nanmedian([x['dice'] for x in rows]):.3f}   "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
