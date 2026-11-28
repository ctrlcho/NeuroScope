"""추가 학습 모델 평가: 최종 프로그램과 같은 단계(아틀라스 위치 추정 → 후보 중심 선택 → 44×60×44 분할)

- 189명: 그 사람을 학습에 안 쓴 fold 모델 1개로 / FS 실패 9명(원본 Analyze): 학습에 안 쓰였으므로 5개 앙상블
- ICV는 모델과 무관 → cohort_final.csv 값을 그대로 씀 (분석은 ft_compare.py)
- 위치 추정(정합, 난수 고정)은 모델과 무관 → loc_final.csv에 저장해 재사용
    python3 ft_eval.py            # 추가 학습 모델 → ft_cv.csv
    python3 ft_eval.py base 3     # 기존 MSD 앙상블로 3명 → cohort_final과 완전히 같은지 확인(평가 경로 검증)
"""
import os, sys, json, glob
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
sys.path[:0] = [RESEARCH + "/pipeline", RESEARCH + "/oasis_apply"]
import numpy as np, pandas as pd, torch
from multiprocessing import Pool

D = RESEARCH + "/finetune"; LOC = f"{D}/loc_final.csv"
FS = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"; RAW = RESEARCH + "/data/OASIS/OASIS-1/Raw"
MODE = sys.argv[1] if len(sys.argv) > 1 else "ft"
FOLD = json.load(open(f"{D}/folds.json"))
_MS = {}

def models(key):
    if key not in _MS:
        import apply_oasis as A
        if key == "base": _MS[key] = A.load_models()
        else:
            from monai.networks.nets import UNet
            ks = range(5) if key == "all" else [key]; ms = []
            for k in ks:
                m = UNet(3, 1, 3, (16, 32, 64, 128), (2, 2, 2), num_res_units=2)
                m.load_state_dict(torch.load(f"{D}/ft_fold{k}.pt", map_location="cpu")); m.eval(); ms.append(m)
            _MS[key] = ms
    return _MS[key]

def job(a):
    torch.set_num_threads(1)
    import apply_oasis as A
    from io_t1 import load_t1
    from loc_cache import locate_all, combine, load_ras
    from seg_auto import seg_side
    from hippo_report import final_seg
    sid, path, src, loc = a
    I, _ = load_t1(path)
    if loc is None:
        c = combine(locate_all(I, exclude=sid))
        loc = {"ID": sid, **{f"{s}{ax}": float(c[s][i]) for s in "LR" for i, ax in enumerate("xyz")}, "spread_L": c["spread_L"], "spread_R": c["spread_R"]}
    ms = models("base" if MODE == "base" else (FOLD[sid] if sid in FOLD else "all"))
    row = {"ID": sid, "src": src}
    S = None
    if src == "mgz":
        disc = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path)))); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
    for s in "LR":
        o, cc = seg_side(I, np.array([loc[f"{s}{ax}"] for ax in "xyz"]), s, ms)
        M, q = final_seg(I, cc, s, ms)
        row.update({s: q["vol_mm3"], f"head_{s}": q["head_mm3"], f"body_{s}": q["body_mm3"], f"shift_{s}": o["shift"],
                    f"largest_frac_{s}": q["largest_frac"], f"touches_box_{s}": q["touches_box"]})
        if S is not None: row[f"dice_{s}"] = A.dice(M > 0, S == {"L": 17, "R": 53}[s])
    return row, loc

if __name__ == "__main__":
    d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv")
    jobs = [(s, f"{FS}/{disc}/{s}/mri/orig.mgz", "mgz") for s, disc in zip(d.ID, d.disc)]
    for s in pd.read_csv(RESEARCH + "/oasis_apply/raw_auto_failed.csv").ID:
        jobs.append((s, glob.glob(f"{RAW}/*/{s}/PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.img")[0], "raw"))
    if MODE == "base": jobs = jobs[: int(sys.argv[2]) if len(sys.argv) > 2 else 3]
    out = f"{D}/ft_cv.csv" if MODE == "ft" else f"{D}/base_check.csv"
    locs = pd.read_csv(LOC).set_index("ID").to_dict("index") if os.path.exists(LOC) else {}
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) and MODE == "ft" else []
    done = {r["ID"] for r in rows}
    jobs = [(s, p, src, ({"ID": s, **locs[s]} if s in locs else None)) for s, p, src in jobs if s not in done]
    def save():
        pd.DataFrame(rows).to_csv(out, index=False); pd.DataFrame.from_dict(locs, orient="index").rename_axis("ID").to_csv(LOC)
    with Pool(2) as p:
        for r, loc in p.imap_unordered(job, jobs):
            rows.append(r); locs[loc["ID"]] = {k: v for k, v in loc.items() if k != "ID"}
            if len(rows) % 10 == 0: save(); print(f"[{len(rows)}/198]", flush=True)
    save(); print(f"[{len(rows)}] 끝", flush=True)
    if MODE == "base":
        c = pd.read_csv(RESEARCH + "/pipeline/cohort_final.csv").set_index("ID")
        for r in rows:
            same = (r["L"], r["R"]) == (c.loc[r["ID"], "L"], c.loc[r["ID"], "R"])
            print(r["ID"], r["L"], r["R"], "| cohort_final", c.loc[r["ID"], "L"], c.loc[r["ID"], "R"], "→", "같음" if same else "다름!")
