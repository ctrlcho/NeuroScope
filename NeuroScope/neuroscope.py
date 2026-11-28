import argparse
import contextlib
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("module-a", "module-b", "module-c"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

VERSION = "0.1"
CUT = 1.645
BORDER = 1.0
FINDINGS = {
    "hippocampus": "해마 부피가 나이, 성별, 머리 크기가 같은 정상인 하위 5% 안에 있음",
    "wmh": "백질 병변이 같은 나이 정상인 상위 5% 안에 있음 (혈관성 변화 가능성)",
    "ventricle": "뇌실이 같은 나이 정상인 상위 5% 안에 있음 (뇌실 확장)",
}
C_FAIL = {"no_ventricle_found", "unusual_brain_mask_volume"}
C_FLAG_TEXT = {
    "no_ventricle_found": "뇌실을 찾지 못함, 뇌실 결과 사용 불가",
    "unusual_brain_mask_volume": "뇌 추출 실패 의심 (뇌 부피가 850~1900 mL 밖), 뇌실 결과 사용 불가",
    "seed_fallback_used": "뇌실 시작점을 기본 위치에서 못 찾음, 그림 확인 권장",
    "evans_out_of_typical_range": "Evans 지수가 흔한 범위(0.18~0.45) 밖",
    "high_lr_asymmetry": "좌우 뇌실 비대칭이 큼, 한쪽만 잡혔을 수 있음, 그림 확인 권장",
    "detached_parts": "뇌실 밖 조각이 섞였을 수 있음, 그림 확인 권장",
}
C_HIDDEN = {"small_ventricle"}
C_NOTE = {"evans_out_of_typical_range"}
RETEST_Z = 0.43
STATUS_RULE = ("해마: z < -1.645 위축 의심, -1.645~-1 경계, 그 외 정상 범위 / "
               "WMH, 뇌실: z > 1.645 많음/큼, 1~1.645 경계, 그 외 정상 범위 / "
               "종합: z > 1.645 높음, 1~1.645 경계, 그 외 정상 범위")
COMPOSITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "composite_model.json")
PART_NAMES = {"hippocampus": "해마", "wmh": "백질 병변", "ventricle": "뇌실"}


def sidecar_scanner(path):
    if not path:
        return None
    base = path[:-7] if path.endswith(".nii.gz") else os.path.splitext(path)[0]
    try:
        with open(base + ".json", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    name = meta.get("ManufacturersModelName") or meta.get("ManufacturerModelName")
    return str(name).replace(" ", "_") if name else None


def status(z, high_is_bad, bad_word):
    if z is None:
        return None
    s = z if high_is_bad else -z
    if s > CUT:
        return bad_word
    if s > BORDER:
        return "경계"
    return "정상 범위"


def run_a(t1, age, sex, scanner, out_dir):
    from hippo import analyze
    return analyze(t1, age=age, sex=sex, out_dir=out_dir, scanner=scanner)


def run_c(t1, age, sex, subject_id, out_dir, device):
    from module_c import process_t1
    return process_t1(t1, out_dir, subject_id=subject_id, device=device, age=age, sex=sex)


def run_b(flair, t1, age, sex, icv_cm3, ventricle_mask, out_dir):
    from wmh.report import analyze
    return analyze(flair, t1, age=age, sex=sex, icv_cm3=icv_cm3, ventricle_mask=ventricle_mask, out_dir=out_dir)


def _part(rep, z, high_is_bad, bad_word, usable, **extra):
    if rep is None:
        return {"z": None, "percentile": None, "status": None, "usable": False, **extra}
    nrm = rep.get("normative") or {}
    return {"z": z, "percentile": nrm.get("percentile"), "status": status(z, high_is_bad, bad_word),
            "usable": bool(usable), **extra}


def composite(s, model):
    if model is None or not s["hippocampus"]["usable"] or s["hippocampus"]["z"] is None:
        return None
    zs = {k: s[k]["z"] if s[k]["usable"] else None for k in model["cols"]}
    score = model["intercept"] + sum(b * (zs[k] or 0.0) for k, b in zip(model["cols"], model["coef"]))
    z = (score - model["cn_mean"]) / model["cn_sd"]
    return {"z": z, "percentile": 50 * (1 + math.erf(z / math.sqrt(2))), "status": status(z, True, "높음"),
            "missing": [PART_NAMES[k] for k, v in zs.items() if v is None]}


def headline(s):
    groups = {"범위 밖": [], "경계": [], "정상 범위": [], "비교 불가": [], "사용 불가": []}
    for k in ("hippocampus", "wmh", "ventricle"):
        p = s[k]
        if not p["usable"]:
            groups["사용 불가"].append(PART_NAMES[k])
        elif p["status"] is None:
            groups["비교 불가"].append(PART_NAMES[k])
        elif p["status"] in ("정상 범위", "경계"):
            groups[p["status"]].append(PART_NAMES[k])
        else:
            groups["범위 밖"].append(PART_NAMES[k])
    return " / ".join(f"{g} {len(v)}개({', '.join(v)})" for g, v in groups.items() if v)


def near_cutoff_note(z):
    line = -BORDER if abs(z + BORDER) < abs(z + CUT) else -CUT
    above, below = ("정상 범위", "경계") if line == -BORDER else ("경계", "위축 의심")
    alt = below if z > line else above
    return (f"해마 판정선({line:g}) 근처 (z {z:+.2f}), 다시 찍으면 '{alt}' 판정으로 바뀔 수 있음 "
            f"(같은 날 재촬영 오차 ±{RETEST_Z})")


def summarize(a, b, c, errors, scanner):
    hz = (a or {}).get("normative", {}).get("z")
    bz = (b or {}).get("normative", {}).get("z")
    cz = (c or {}).get("normative", {}).get("z")
    s = {
        "hippocampus": _part(a, hz, False, "위축 의심", (a or {}).get("qc", {}).get("usable"),
                             near_cutoff=bool((a or {}).get("normative", {}).get("near_cutoff"))),
        "wmh": _part(b, bz, True, "많음", (b or {}).get("qc", {}).get("usable"),
                     lesion_volume_ml=(b or {}).get("wmh", {}).get("lesion_volume_ml")),
        "ventricle": _part(c, cz, True, "큼", c is not None and not set(c.get("qc_flags", [])) & C_FAIL,
                           ventricle_volume_ml=(c or {}).get("ventricle_volume_ml")),
    }
    s["status_rule"] = STATUS_RULE
    s["findings"] = [FINDINGS[k] for k in ("hippocampus", "wmh", "ventricle")
                     if s[k]["usable"] and s[k]["status"] in ("위축 의심", "많음", "큼")]
    s["headline"] = headline(s)
    model = _load(COMPOSITE_PATH)
    s["composite"] = composite(s, model)
    w = [f"모듈 {m} 실행 실패" for m in errors]
    notes = []
    if model is None:
        s["composite_note"] = "종합 점수 기준이 없음 (NeuroScope/build_composite.py로 만듦)"
    elif s["composite"] is None:
        s["composite_note"] = "해마 결과가 없어 종합 점수를 계산하지 않음"
    else:
        s["composite_note"] = model["note"]
        if s["composite"]["missing"]:
            notes.append(f"종합 점수에서 {', '.join(s['composite']['missing'])} 결과가 빠져 정상 평균값(z 0)으로 계산함")
    if a is not None:
        if not a["qc"].get("usable"):
            w.append("해마 분할 실패 의심, 해마 결과 사용 불가")
        elif a["normative"].get("near_cutoff") and hz is not None:
            notes.append(near_cutoff_note(hz))
        if a["normative"].get("age_in_range") is False:
            w.append("나이가 해마 기준표 범위 밖")
    if b is not None:
        w += [f"백질 병변: {f}" for f in b["qc"].get("flags", [])]
        if b.get("normative", {}).get("age_in_range") is False:
            w.append("나이가 WMH 기준표 범위 밖")
        b_scanner = b.get("input", {}).get("scanner")
        if scanner and b_scanner not in (scanner, "?"):
            w.append(f"A와 B가 쓴 장비 이름이 다름 (A {scanner}, B {b_scanner})")
        if scanner and b_scanner == "?":
            w.append(f"B는 FLAIR json이 없어 장비를 몰라 기본 장비 기준으로 계산함 (A는 {scanner})")
    if c is not None:
        flags = [f for f in c.get("qc_flags", []) if f not in C_HIDDEN]
        w += [C_FLAG_TEXT.get(f, f"뇌실: {f}") for f in flags if f not in C_NOTE]
        notes += [C_FLAG_TEXT[f] for f in flags if f in C_NOTE]
        if c.get("normative", {}).get("age_in_range") is False:
            w.append("나이가 뇌실 기준표 범위 밖")
    s["warnings"] = sorted(w, key=lambda x: not ("실행 실패" in x or "사용 불가" in x))
    s["notes"] = notes
    return s


@contextlib.contextmanager
def _scratch():
    tmp = tempfile.mkdtemp(prefix="neuroscope_")
    old, tempfile.tempdir = tempfile.tempdir, tmp
    try:
        yield
    finally:
        tempfile.tempdir = old
        shutil.rmtree(tmp, ignore_errors=True)


def _try(errors, key, fn, *args):
    try:
        with _scratch():
            return fn(*args)
    except Exception:
        errors[key] = traceback.format_exc(limit=4)
        return None


def analyze_steps(t1, flair=None, age=None, sex=None, subject_id="subject", out_dir="neuroscope_out",
                  scanner=None, device="cuda"):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    scanner = scanner or sidecar_scanner(flair) or sidecar_scanner(t1)
    errors = {}
    a = _try(errors, "A", run_a, t1, age, sex, scanner, os.path.join(out_dir, "A"))
    yield "A", a
    c_dir = os.path.join(out_dir, "C")
    c = _try(errors, "C", run_c, t1, age, sex, subject_id, c_dir, device)
    yield "C", c
    b = None
    if flair:
        icv = (a or {}).get("icv", {}).get("cm3")
        vmask = os.path.join(c_dir, c["files"]["ventricle_mask"]) if c else None
        b = _try(errors, "B", run_b, flair, t1, age, sex, icv, vmask, os.path.join(out_dir, "B"))
    else:
        errors["B"] = "FLAIR 없음"
    yield "B", b
    res = {
        "neuroscope_version": VERSION,
        "subject": {"id": subject_id, "age": age, "sex": sex, "scanner": scanner},
        "input": {"t1": t1, "flair": flair},
        "summary": summarize(a, b, c, errors, scanner),
        "A_hippocampus": a, "B_wmh": b, "C_ventricle": c,
        "errors": errors,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    yield "done", res


def analyze(t1, flair=None, age=None, sex=None, subject_id="subject", out_dir="neuroscope_out",
            scanner=None, device="cuda"):
    for _, res in analyze_steps(t1, flair, age, sex, subject_id, out_dir, scanner, device):
        pass
    return res


def _num(v):
    return float(v) if v not in (None, "") else None


def table_row(res):
    a, b, c = res["A_hippocampus"] or {}, res["B_wmh"] or {}, res["C_ventricle"] or {}
    s = res["summary"]
    return {
        "a_total_mm3": a.get("hippocampus", {}).get("total_mm3"),
        "a_z": s["hippocampus"]["z"], "icv_cm3": a.get("icv", {}).get("cm3"),
        "a_usable": s["hippocampus"]["usable"],
        "wmh_ml": b.get("wmh", {}).get("lesion_volume_ml"), "b_z": s["wmh"]["z"],
        "b_usable": s["wmh"]["usable"], "b_scanner": b.get("input", {}).get("scanner"),
        "ventricle_ml": c.get("ventricle_volume_ml"), "brain_mask_ml": c.get("brain_mask_volume_ml"),
        "c_z": s["ventricle"]["z"], "c_usable": s["ventricle"]["usable"],
        "comp_z": (s.get("composite") or {}).get("z"),
        "errors": ",".join(res["errors"]),
    }


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def batch(list_csv, out_root, device="cuda", limit=None, part="1/1", redo_errors=False):
    with open(list_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    k, n = (int(v) for v in part.split("/"))
    done = 0
    for i, r in enumerate(rows, 1):
        if (i - 1) % n != k - 1:
            continue
        d = os.path.join(out_root, r["id"])
        prev = _load(os.path.join(d, "result.json"))
        if prev is not None and not (redo_errors and prev["errors"]):
            continue
        if limit is not None and done >= limit:
            break
        t0 = time.time()
        try:
            res = analyze(r["t1"], r.get("flair") or None, _num(r.get("age")), r.get("sex") or None,
                          r["id"], d, r.get("scanner") or None, device)
            err = ",".join(res["errors"]) or "ok"
        except Exception as e:
            err = f"중단: {e}"
        done += 1
        print(f"[{i}/{len(rows)}] {r['id']} {time.time() - t0:.0f}s {err}", flush=True)
    write_table(rows, out_root)


def rescore(list_csv, out_root):
    from module_c.normative import normative as c_normative
    from wmh.report import renormalize
    with open(list_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = 0
    for r in rows:
        path = os.path.join(out_root, r["id"], "result.json")
        res = _load(path)
        if res is None:
            continue
        subj, b, c = res["subject"], res["B_wmh"], res["C_ventricle"]
        if b:
            renormalize(b)
        if c:
            c["normative"] = c_normative(c["ventricle_volume_ml"], c["brain_mask_volume_ml"], subj["age"], subj["sex"])
        res["summary"] = summarize(res["A_hippocampus"], b, c, res["errors"], subj["scanner"])
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        n += 1
    print(f"{n}명 다시 계산 (B, C 정상 기준과 종합 점수)")
    write_table(rows, out_root)


def write_table(rows, out_root):
    out = []
    for r in rows:
        res = _load(os.path.join(out_root, r["id"], "result.json"))
        if res is None:
            continue
        row = dict(r)
        if not row.get("scanner"):
            row["scanner"] = res["subject"]["scanner"]
        row.update(table_row(res))
        out.append(row)
    if not out:
        return
    path = os.path.join(out_root, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    bad = sum(bool(o["errors"]) for o in out)
    print(f"{len(out)}명 → {path} (오류 있는 사람 {bad}, 결과 없는 사람 {len(rows) - len(out)})")


def main():
    ap = argparse.ArgumentParser(description="NeuroScope 통합 실행 (A 해마, B WMH, C 뇌실)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    one = sp.add_parser("one")
    one.add_argument("--t1", required=True)
    one.add_argument("--flair")
    one.add_argument("--age", type=float)
    one.add_argument("--sex")
    one.add_argument("--id", default="subject")
    one.add_argument("--out", default="neuroscope_out")
    one.add_argument("--scanner")
    one.add_argument("--device", default="cuda")
    bt = sp.add_parser("batch")
    bt.add_argument("list_csv")
    bt.add_argument("out_root")
    bt.add_argument("--device", default="cuda")
    bt.add_argument("--limit", type=int)
    bt.add_argument("--part", default="1/1")
    bt.add_argument("--redo-errors", action="store_true")
    rs = sp.add_parser("rescore", help="다시 돌리지 않고 B, C z와 종합 점수만 새 기준으로 다시 계산")
    rs.add_argument("list_csv")
    rs.add_argument("out_root")
    a = ap.parse_args()
    if a.cmd == "one":
        res = analyze(a.t1, a.flair, a.age, a.sex, a.id, a.out, a.scanner, a.device)
        print(json.dumps({"summary": res["summary"], "errors": list(res["errors"]), "runtime_s": res["runtime_s"]},
                         ensure_ascii=False, indent=1))
    elif a.cmd == "rescore":
        rescore(a.list_csv, a.out_root)
    else:
        batch(a.list_csv, a.out_root, a.device, a.limit, a.part, a.redo_errors)


if __name__ == "__main__":
    main()
