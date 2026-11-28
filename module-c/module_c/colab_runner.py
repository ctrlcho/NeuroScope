"""
Colab 대량 실행용. 구글 드라이브의 module_c 폴더를 입력/출력으로 쓰며, 세션이 끊겨도 다시 실행하면 이어서 처리한다.

드라이브 폴더 구조
    module_c/
      manifest.csv, demographics.xlsx
      t1_first_visit/{MRI ID}.nii.gz   (필수)
      t1_followup/{MRI ID}.nii.gz      (선택)
      results/                         (자동 생성)
        json/{id}_result.json          대상자별 최종 결과. 이 파일이 있으면 '완료'로 간주
        brain/{id}_brain.nii.gz        HD-BET 결과 (재실행 시 재사용)
        synthseg/{id}_synthseg.nii.gz  SynthSeg 결과 (검증용, 재사용)
        ventricles/{id}_ventricles.nii.gz
        overlay/{id}_overlay.png
        errors/{id}.txt                실패 기록
        module_c_results.csv, figures/ (summarize 실행 시)
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .pipeline import analyze_brain, run_hdbet

RESULT_SUBDIRS = ("json", "brain", "synthseg", "ventricles", "overlay", "errors", "figures")


def _paths(drive_dir):
    # 드라이브가 연결 안 된 상태에서 폴더를 만들면 이후 마운트가 막히므로, 입력부터 확인한다
    if not os.path.exists(os.path.join(drive_dir, "manifest.csv")):
        raise FileNotFoundError(f"{drive_dir}/manifest.csv 가 없습니다. 2번 셀(드라이브 연결)을 먼저 실행했는지, "
                                f"module_c 폴더가 '내 드라이브' 바로 아래에 있는지 확인하세요.")
    res = os.path.join(drive_dir, "results")
    p = {k: os.path.join(res, k) for k in RESULT_SUBDIRS}
    p["root"] = res
    for d in p.values():
        os.makedirs(d, exist_ok=True)
    return p


def _fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}시간 {sec % 3600 // 60}분" if sec >= 3600 else f"{sec // 60}분 {sec % 60}초"


def plan(drive_dir, retry_errors=False):
    """manifest 순서대로 (입력 있음, 아직 안 끝남) 대상자 목록을 만든다."""
    p = _paths(drive_dir)
    man = pd.read_csv(os.path.join(drive_dir, "manifest.csv")).sort_values("order")
    rows = []
    for _, r in man.iterrows():
        mid = r["MRI ID"]
        src = os.path.join(drive_dir, r["folder"], f"{mid}.nii.gz")
        rows.append({
            "MRI ID": mid,
            "src": src,
            "available": os.path.exists(src),
            "done": os.path.exists(os.path.join(p["json"], f"{mid}_result.json")),
            "error": os.path.exists(os.path.join(p["errors"], f"{mid}.txt")),
            "first_visit": bool(r["first_visit"]),
        })
    df = pd.DataFrame(rows)
    pending = df[df.available & ~df.done & (retry_errors | ~df.error)]
    return df, pending


def _run_synthseg(t1_paths, out_paths, repo, log):
    in_txt, out_txt = "/tmp/module_c_ss_in.txt", "/tmp/module_c_ss_out.txt"
    with open(in_txt, "w") as f:
        f.write("\n".join(t1_paths))
    with open(out_txt, "w") as f:
        f.write("\n".join(out_paths))
    r = subprocess.run([sys.executable, os.path.join(repo, "scripts", "commands", "SynthSeg_predict.py"),
                        "--i", in_txt, "--o", out_txt, "--v1"], capture_output=True, text=True)
    if r.returncode != 0:
        log("  [경고] SynthSeg 실패, 이번 묶음은 검증 없이 진행:\n" + (r.stderr or r.stdout)[-800:])


def run_batch(drive_dir, work_dir="/content/work", chunk=10, run_synthseg=True,
              synthseg_repo="/content/SynthSeg_repo", hdbet_device="cuda", hdbet_tta=True,
              max_new=None, retry_errors=False, log=print):
    p = _paths(drive_dir)
    allrows, pending = plan(drive_dir, retry_errors)
    total = int(allrows.available.sum())
    done_before = int((allrows.available & allrows.done).sum())
    if max_new is not None:
        pending = pending.head(max_new)
    log(f"입력 {total}개 중 완료 {done_before}개, 이번에 처리할 대상 {len(pending)}개 "
        f"(첫 방문 {int(pending.first_visit.sum())}, 추가 방문 {int((~pending.first_visit).sum())})")
    if len(pending) == 0:
        return

    t_start = time.time()
    n_new = 0
    items = list(pending[["MRI ID", "src"]].itertuples(index=False, name=None))
    for c0 in range(0, len(items), chunk):
        batch = items[c0:c0 + chunk]
        # 작업 폴더를 묶음마다 비워서 HD-BET 폴더 입력에 이번 묶음만 들어가게 한다
        shutil.rmtree(work_dir, ignore_errors=True)
        dirs = {k: os.path.join(work_dir, k) for k in ("t1", "bet_in", "bet_out", "brain", "synthseg", "out")}
        for d in dirs.values():
            os.makedirs(d)

        need_bet = []
        for mid, src in batch:
            shutil.copy(src, os.path.join(dirs["t1"], f"{mid}.nii.gz"))
            saved_brain = os.path.join(p["brain"], f"{mid}_brain.nii.gz")
            if os.path.exists(saved_brain):
                shutil.copy(saved_brain, os.path.join(dirs["brain"], f"{mid}_brain.nii.gz"))
            else:
                shutil.copy(os.path.join(dirs["t1"], f"{mid}.nii.gz"), os.path.join(dirs["bet_in"], f"{mid}.nii.gz"))
                need_bet.append(mid)

        # 1) HD-BET: 묶음 전체를 한 번에 (모델을 한 번만 불러옴)
        if need_bet:
            try:
                run_hdbet(dirs["bet_in"], dirs["bet_out"], device=hdbet_device, tta=hdbet_tta)
            except Exception as e:
                # 묶음 중 하나 때문에 전체가 실패하면, 한 명씩 다시 돌려서 진짜 문제 있는 대상자만 실패로 남긴다
                log(f"  [경고] HD-BET 묶음 실패, 한 명씩 다시 시도: {str(e)[-300:]}")
                for mid in need_bet:
                    out = os.path.join(dirs["bet_out"], f"{mid}.nii.gz")
                    if os.path.exists(out):
                        continue
                    single_in = os.path.join(work_dir, "single", mid)
                    os.makedirs(single_in, exist_ok=True)
                    shutil.copy(os.path.join(dirs["bet_in"], f"{mid}.nii.gz"), single_in)
                    try:
                        run_hdbet(single_in, dirs["bet_out"], device=hdbet_device, tta=hdbet_tta)
                    except Exception as e2:
                        log(f"  [오류] {mid} HD-BET 실패: {str(e2)[-300:]}")
            for mid in need_bet:
                out = os.path.join(dirs["bet_out"], f"{mid}.nii.gz")
                if os.path.exists(out):
                    local_brain = os.path.join(dirs["brain"], f"{mid}_brain.nii.gz")
                    shutil.move(out, local_brain)
                    shutil.copy(local_brain, os.path.join(p["brain"], f"{mid}_brain.nii.gz"))

        # 2) SynthSeg (검증용): 드라이브에 없는 것만 묶음 단위로
        seg_local = {}
        if run_synthseg:
            todo_in, todo_out = [], []
            for mid, _ in batch:
                saved = os.path.join(p["synthseg"], f"{mid}_synthseg.nii.gz")
                local = os.path.join(dirs["synthseg"], f"{mid}_synthseg.nii.gz")
                if os.path.exists(saved):
                    shutil.copy(saved, local)
                else:
                    todo_in.append(os.path.join(dirs["t1"], f"{mid}.nii.gz"))
                    todo_out.append(local)
            if todo_in:
                _run_synthseg(todo_in, todo_out, synthseg_repo, log)
                for local in todo_out:
                    if os.path.exists(local):
                        shutil.copy(local, os.path.join(p["synthseg"], os.path.basename(local)))
            for mid, _ in batch:
                local = os.path.join(dirs["synthseg"], f"{mid}_synthseg.nii.gz")
                seg_local[mid] = local if os.path.exists(local) else None

        # 3) 측정 및 저장 (json을 맨 마지막에 저장해서, json이 있으면 모든 파일이 저장된 것)
        for mid, _ in batch:
            t0 = time.time()
            brain = os.path.join(dirs["brain"], f"{mid}_brain.nii.gz")
            try:
                if not os.path.exists(brain):
                    raise RuntimeError("HD-BET 결과 없음")
                res = analyze_brain(brain, dirs["out"], mid, synthseg_path=seg_local.get(mid))
                shutil.copy(os.path.join(dirs["out"], f"{mid}_ventricles.nii.gz"), p["ventricles"])
                shutil.copy(os.path.join(dirs["out"], f"{mid}_overlay.png"), p["overlay"])
                shutil.copy(os.path.join(dirs["out"], f"{mid}_result.json"), p["json"])
                err = os.path.join(p["errors"], f"{mid}.txt")
                if os.path.exists(err):
                    os.remove(err)
            except Exception:
                with open(os.path.join(p["errors"], f"{mid}.txt"), "w") as f:
                    f.write(traceback.format_exc())
                log(f"  [오류] {mid}: 실패 기록 -> results/errors/{mid}.txt")
                continue
            n_new += 1
            elapsed = time.time() - t_start
            per = elapsed / n_new
            left = (len(items) - n_new) * per
            val = res.get("validation") or {}
            dice = val.get("dice_vs_synthseg")
            ev = res["evans_index"]
            log(f"[{done_before + n_new}/{total}] {mid}  부피 {res['ventricle_volume_ml']:.1f} mL  "
                f"Evans {ev if ev is None else round(ev, 3)}  "
                f"Dice {'-' if dice is None else round(dice, 3)}  "
                f"표시 {res['qc_flags'] or '-'}  | 평균 {per:.0f}초/명, 남은 예상 {_fmt_time(left)}")
    log(f"이번 세션 완료: {n_new}명, {_fmt_time(time.time() - t_start)}")


def collect(drive_dir):
    """드라이브의 결과 json을 표 하나로 모은다."""
    p = _paths(drive_dir)
    man = pd.read_csv(os.path.join(drive_dir, "manifest.csv"))
    rows = []
    for fp in sorted(glob.glob(os.path.join(p["json"], "*_result.json"))):
        with open(fp) as f:
            r = json.load(f)
        val = r.pop("validation", None) or {}
        rows.append({
            "MRI ID": r["subject_id"],
            "ventricle_volume_ml": r["ventricle_volume_ml"],
            "brain_mask_volume_ml": r["brain_mask_volume_ml"],
            "ventricle_ratio_pct": r["ventricle_ratio_pct"],
            "evans_index": r["evans_index"],
            "lateral_asymmetry": r["lateral_asymmetry"],
            "detached_fraction": r["detached_fraction"],
            "seed_tier": r["seed_tier"],
            "qc_flags": ";".join(r["qc_flags"]),
            "needs_review": r["needs_review"],
            **val,
        })
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    df = res.merge(man, on="MRI ID", how="left")
    for col in ("evans_index", "ventricle_volume_ml", "ventricle_ratio_pct", "synthseg_ventricle_ml",
                "synthseg_evans_index", "dice_vs_synthseg"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["ventricle_pct_eTIV"] = 100.0 * df["ventricle_volume_ml"] / df["eTIV"]
    df.to_csv(os.path.join(p["root"], "module_c_results.csv"), index=False)
    return df
