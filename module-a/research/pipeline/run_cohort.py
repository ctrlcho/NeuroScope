"""최종 프로그램(hippo_report.analyze)으로 60세 이상 198명 전원을 처음부터 끝까지 다시 처리: 보고할 숫자는 이 결과로 통일

189명: FreeSurfer orig.mgz 입력(FreeSurfer 해마와 Dice 계산), 9명: OASIS 원본 Analyze 입력
아틀라스로 쓰인 사람은 자기 자신을 아틀라스에서 뺌(_exclude). ANTs 난수 고정으로 다시 돌려도 같은 결과.
"""
import os, sys, glob
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
sys.path[:0] = [RESEARCH + "/pipeline", RESEARCH + "/oasis_apply"]
import numpy as np, pandas as pd, torch
from multiprocessing import Pool

OUT = RESEARCH + "/pipeline/cohort_final.csv"
FS = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"; RAW = RESEARCH + "/data/OASIS/OASIS-1/Raw"
CL = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv").set_index("ID")

def job(a):
    torch.set_num_threads(1)
    from hippo_report import analyze
    import apply_oasis as A
    from loc_cache import load_ras
    sid, path, src = a
    rep, M = analyze(path, float(CL.loc[sid, "Age"]), CL.loc[sid, "M/F"], make_figure=False, return_mask=True, _exclude=sid)
    h, q = rep["hippocampus"], rep["qc"]["metrics"]
    row = dict(ID=sid, src=src, L=h["left_mm3"], R=h["right_mm3"], ICV=rep["icv"]["cm3"], icv_spread=rep["icv"]["spread_pct"],
               asym=h["asymmetry_pct"], n_flags=len(rep["qc"]["flags"]), flags=" | ".join(rep["qc"]["flags"]), runtime=rep["runtime_s"])
    for s in "LR":
        for k in ("model_agreement", "largest_frac", "mean_confidence", "spread_mm", "shift_mm", "touches_box", "head_mm3", "body_mm3"):
            row[f"{k}_{s}"] = q[s][k]
    if src == "mgz":
        disc = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
        S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz"); half = M.shape[0] // 2; xs = np.arange(M.shape[0])[:, None, None]
        row["dice_L"] = A.dice((M > 0) & (xs < half), S == 17); row["dice_R"] = A.dice((M > 0) & (xs >= half), S == 53)
    return row

if __name__ == "__main__":
    d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv")
    jobs = [(s, f"{FS}/{disc}/{s}/mri/orig.mgz", "mgz") for s, disc in zip(d.ID, d.disc)]
    for s in pd.read_csv(RESEARCH + "/oasis_apply/raw_auto_failed.csv").ID:
        jobs.append((s, glob.glob(f"{RAW}/*/{s}/PROCESSED/MPRAGE/SUBJ_111/*_sbj_111.img")[0], "raw"))
    assert len(jobs) == 198
    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []  # 컨테이너가 중간에 꺼져도 이어서 처리
    done = {r["ID"] for r in rows}; jobs = [j for j in jobs if j[0] not in done]
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            rows.append(r); n = len(rows)
            if n % 10 == 0 or n == 198:
                pd.DataFrame(rows).to_csv(OUT, index=False); print(f"[{n}/198]", flush=True)
