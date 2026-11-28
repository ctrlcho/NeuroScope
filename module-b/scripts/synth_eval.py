"""합성 병변 평가 (재개 가능).

정답을 아는 병변을 젊은 대조군 T1 에 심고 파이프라인을 채점한다.
  1) 임계값 스윕 -> Dice 곡선으로 작동점 선택
  2) 도메인 시프트(전역 배율 + 바이어스 필드) 하에서
       (a) 조직 앵커 정규화 파이프라인  vs  (b) 고정 절대강도 임계
     를 비교 -> 정규화가 왜 필요한지 수치로 보인다.

사용법:  python3 scripts/synth_eval.py [최대 처리 인원]
"""
import sys, os, json, time, gc, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from _prep import setup, ROOT
from wmh.io_oasis import load_subject
from wmh.preprocess import wm_territory, lesion_score, normative_deviation
from wmh.segment import hysteresis_grow, cleanup
from wmh.metrics import evaluate
from wmh.synth import insert_lesions, domain_shift
from wmh import cache

OUTDIR = cache.path("synth"); os.makedirs(OUTDIR, exist_ok=True)
GROWS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
SHIFTS = [("원본", 1.0, 0.0), ("배율 0.75", 0.75, 0.0), ("배율 1.35", 1.35, 0.0),
          ("바이어스 25%", 1.0, 0.25), ("배율0.75+바이어스", 0.75, 0.25)]


def territory_of(seg, pri, cfg, voxel):
    t, _, dv = wm_territory(seg, pri, voxel, p_wm_min=cfg.p_wm_min, p_gm_max=cfg.p_gm_max,
        wm_closing_mm=cfg.wm_closing_mm, erode_ventricle_mm=cfg.erode_ventricle_mm,
        erode_csf_mm=cfg.erode_csf_mm, exclude_cortex_mm=cfg.exclude_cortex_mm)
    return t, dv


def main(limit=3):
    cfg, pri, nm = setup()
    controls = [str(s) for s in nm["sids"]]
    todo = [s for s in controls if not os.path.exists(f"{OUTDIR}/{s}.json")]
    print(f"남은 대조군 {len(todo)}명, 이번에 {min(limit,len(todo))}명", flush=True)

    for sid in todo[:limit]:
        t0 = time.time()
        s = load_subject(ROOT, sid)
        terr0, dvent = territory_of(s.seg, pri, cfg, s.voxel_mm)
        raw0, anc0 = lesion_score(s.t1, s.seg, terr0, cfg, s.voxel_mm)

        img_s, gt, specs = insert_lesions(
            s.t1, s.seg, terr0, dvent, s.voxel_mm, seed=zlib.crc32(sid.encode()) % 10000,   # 파이썬 hash() 는 실행마다 달라져 재현이 안 된다
            gm_peak=anc0["gm_peak"], wm_peak=anc0["wm_peak"])

        rec = {"sid": sid, "n_lesions": len(specs),
               "gt_volume_ml": float(gt.sum()) * float(np.prod(s.voxel_mm)) / 1000.0,
               "sweep": [], "shift": []}

        # --- (1) 임계값 스윕 (시프트 없음) ---
        terr, _ = territory_of(s.seg, pri, cfg, s.voxel_mm)
        raw, _ = lesion_score(img_s, s.seg, terr, cfg, s.voxel_mm)
        dev = normative_deviation(raw, nm, cfg.normative_floor, raw0)
        terr_e = terr & (raw < cfg.max_t) & (nm["cover"] >= cfg.min_cover)
        gt_e = gt & terr_e
        for g in GROWS:
            m = cleanup(hysteresis_grow(dev, terr_e, g + 1.5, g), s.voxel_mm, cfg.min_lesion_mm3)
            rec["sweep"].append({"grow_t": g} | evaluate(m, gt_e))

        # --- (2) 도메인 시프트 ---
        # (b) 비교군: 원본에서 고른 '절대 강도 임계'를 그대로 시프트 영상에 적용
        g_op = cfg.grow_t
        thr_abs = anc0["wm_peak"] - g_op * 0.0  # placeholder, 아래에서 계산
        # 원본 영상에서 우리 작동점과 같은 개수의 복셀을 자르는 절대 임계값을 찾는다
        m_ref = cleanup(hysteresis_grow(dev, terr_e, g_op + 1.5, g_op), s.voxel_mm, cfg.min_lesion_mm3)
        k = int(m_ref.sum())
        vals = np.sort(img_s[terr_e])
        thr_abs = float(vals[min(k, len(vals) - 1)])   # 이보다 어두우면 병변이라고 보는 고정 문턱

        for name, gain, bias in SHIFTS:
            img_d = domain_shift(img_s, gain, bias, seed=7)
            raw_d, anc_d = lesion_score(img_d, s.seg, terr, cfg, s.voxel_mm)
            dev_d = normative_deviation(raw_d, nm, cfg.normative_floor, raw0)
            terr_d = terr & (raw_d < cfg.max_t) & (nm["cover"] >= cfg.min_cover)
            m_norm = cleanup(hysteresis_grow(dev_d, terr_d, g_op + 1.5, g_op),
                             s.voxel_mm, cfg.min_lesion_mm3)
            m_abs = cleanup((img_d < thr_abs) & terr_d, s.voxel_mm, cfg.min_lesion_mm3)
            rec["shift"].append({
                "name": name, "gain": gain, "bias": bias,
                "normalized": evaluate(m_norm, gt & terr_d),
                "absolute": evaluate(m_abs, gt & terr_d),
                "wm_peak": float(anc_d["wm_peak"]), "gm_peak": float(anc_d["gm_peak"]),
            })

        with open(f"{OUTDIR}/{sid}.json", "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
        best = max(rec["sweep"], key=lambda r: r["dice"])
        print(f"  {sid}  GT={rec['gt_volume_ml']:.1f}mL  best Dice={best['dice']:.3f} "
              f"@grow_t={best['grow_t']}  [{time.time()-t0:.1f}s]", flush=True)
        del s, img_s, gt, dev, raw, terr, terr_e
        gc.collect()
    print("done")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
