#!/usr/bin/env python3
"""OASIS-3 임상 분석: 2주차에 OASIS-1 (n=25, T1) 로는 답하지 못한 질문들을 FLAIR 로 다시 묻는다.

  Q1 WMH 는 나이와 함께 늘어나는가                (타당성 확인 - 이게 안 나오면 측정이 틀린 것)
  Q2 WMH 는 인지저하(CDR, MMSE)와 관련 있는가
  Q3 나이를 통제해도 남는가                      (OASIS-1 에서는 ρ +0.235 -> -0.045 로 사라졌다)
  Q4 심부 병변이 뇌실주위 병변보다 더 특이적인가
  Q5 대비 교란: 스캐너, 영상 대비가 측정값을 흔드는가 (OASIS-1 T1 에서 ρ -0.746)
  Q6 종단: 같은 사람에서 WMH 가 시간에 따라 늘어나는가

입력
  out/oasis3_results.csv                 (run_oasis3.py)
  임상 CSV 폴더 (--clinical, 기본 ~/0_repos/ku/oasis3_clinical)
      NITRC-IR OASIS3 의 'OASIS3_data_files' 에서 받은 CSV 들을 그대로 넣으면 된다.
      열 이름이 판마다 조금씩 달라서 자동으로 찾는다 (찾은 열을 화면에 출력한다).
  임상 CSV 가 없으면 out/oasis3_sessions_meta.csv 의 나이만 쓴다.

  python3 scripts/analyze_oasis3.py
  -> out/oasis3_analysis.json, out/oasis3_merged.csv, out/figs/oasis3_clinical.png (n>=10)

통계는 전부 순위 기반(Spearman, Mann-Whitney)이다. WMH 부피는 오른쪽으로 크게 치우쳐
있어 평균, 피어슨이 소수의 중증 사례에 끌려간다. 편상관은 순위 잔차로 계산한다.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_N = 10          # 이보다 적으면 검정하지 않는다 (숫자만 나열)
WINDOW_DAYS = 365   # MR 날짜와 임상 평가 날짜가 이 안에 있어야 붙인다 (공식 matchup 스크립트와 같은 값)


# ----------------------------------------------------------------------------
# 임상 CSV 자동 인식
# ----------------------------------------------------------------------------
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


CANDS = {
    "subject": ["oasisid", "subject", "subjectid", "oasis3id", "subj"],
    "days": ["daystovisit", "dayssinceentry", "days", "visitdays"],
    "age_visit": ["ageatvisit", "age"],
    "age_entry": ["ageatentry", "ageentry"],
    "cdr": ["cdrtot", "cdr", "cdrglobal", "cdrglob"],
    "cdr_sb": ["cdrsum", "sumbox", "cdrsb"],
    "mmse": ["mmse", "mmsetotal", "naccmmse"],
    "sex": ["gender", "sex", "mf"],
    "educ": ["educ", "education"],
    "apoe": ["apoe"],
}


def find_col(header, key):
    hn = {_norm(h): h for h in header}
    for c in CANDS[key]:
        if c in hn:
            return hn[c]
    return None


def days_from_any(row):
    for v in row.values():
        m = re.search(r"_d(\d{4,5})\b", str(v))
        if m:
            return int(m.group(1))
    return None


def subj_from_any(row):
    for v in row.values():
        m = re.search(r"(OAS3\d{4})", str(v))
        if m:
            return m.group(1)
    return None


def _num(x):
    try:
        v = float(str(x).strip())
        return v if np.isfinite(v) else None
    except Exception:
        return None


def load_clinical(folder):
    """-> (visits: {subj: [(days, {cdr, mmse, age_visit, ...})]}, demo: {subj: {...}}, log)"""
    visits, demo, log = {}, {}, []
    for p in sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)):
        with open(p, newline="", encoding="utf-8-sig", errors="ignore") as f:
            rd = csv.DictReader(f)
            hdr = rd.fieldnames or []
            cols = {k: find_col(hdr, k) for k in CANDS}
            has_clin = cols["cdr"] or cols["mmse"]
            has_demo = cols["age_entry"] or cols["sex"] or cols["educ"] or cols["apoe"]
            if not (has_clin or has_demo):
                continue
            log.append(f"{os.path.basename(p)}: " +
                       ", ".join(f"{k}={v}" for k, v in cols.items() if v))
            for row in rd:
                s = (row.get(cols["subject"]) if cols["subject"] else None) or subj_from_any(row)
                if not s:
                    continue
                s = subj_from_any({"x": s}) or s
                if has_demo:
                    d = demo.setdefault(s, {})
                    for k in ("age_entry", "sex", "educ", "apoe"):
                        if cols[k] and row.get(cols[k], "") != "":
                            d[k] = row[cols[k]]
                if has_clin:
                    dd = _num(row.get(cols["days"])) if cols["days"] else None
                    dd = dd if dd is not None else days_from_any(row)
                    if dd is None:
                        continue
                    rec = {k: _num(row.get(cols[k])) for k in ("cdr", "cdr_sb", "mmse", "age_visit")
                           if cols[k]}
                    visits.setdefault(s, []).append((int(dd), rec))
    return visits, demo, log


def nearest(vis, days, key):
    best = None
    for d, rec in vis or []:
        if rec.get(key) is None:
            continue
        gap = abs(d - days)
        if gap <= WINDOW_DAYS and (best is None or gap < best[0]):
            best = (gap, rec[key])
    return (best[1], best[0]) if best else (None, None)


# ----------------------------------------------------------------------------
# 통계 도우미
# ----------------------------------------------------------------------------
def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_N:
        return dict(n=int(ok.sum()), rho=None, p=None, note=f"n<{MIN_N}, 검정 안 함")
    if np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return dict(n=int(ok.sum()), rho=None, p=None, note="한쪽 값이 전부 같음")
    r, p = stats.spearmanr(x[ok], y[ok])
    return dict(n=int(ok.sum()), rho=float(r), p=float(p))


def partial_spear(x, y, *zs):
    """zs (공변량 여러 개 가능)를 통제한 x-y 순위 편상관 (순위로 바꾼 뒤 선형 잔차끼리 상관)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.asarray(c, float) for c in zs])
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    if ok.sum() < MIN_N + Z.shape[1]:
        return dict(n=int(ok.sum()), rho=None, p=None, note="n 부족")
    rx, ry = stats.rankdata(x[ok]), stats.rankdata(y[ok])
    RZ = np.column_stack([np.ones(ok.sum())] + [stats.rankdata(Z[ok, j]) for j in range(Z.shape[1])])
    ex = rx - RZ @ np.linalg.lstsq(RZ, rx, rcond=None)[0]
    ey = ry - RZ @ np.linalg.lstsq(RZ, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = ok.sum() - 2 - Z.shape[1]
    t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    p = float(2 * stats.t.sf(abs(t), df))
    return dict(n=int(ok.sum()), rho=r, p=p)


def mwu(a, b):
    a, b = [np.asarray(v, float) for v in (a, b)]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if min(len(a), len(b)) < 5:
        return dict(n=[len(a), len(b)], p=None, note="그룹당 5명 미만")
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return dict(n=[len(a), len(b)], median=[float(np.median(a)), float(np.median(b))],
                auc=float(u / (len(a) * len(b))), p=float(p))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "out", "oasis3_results.csv"))
    ap.add_argument("--clinical", default=os.path.expanduser("~/0_repos/ku/oasis3_clinical"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "oasis3_analysis.json"))
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.results)))
    for r in rows:
        for k, v in list(r.items()):
            f = _num(v)
            if f is not None and k not in ("session", "subject", "scanner", "seg_used"):
                r[k] = f
        r["days"] = int(r["days"])

    visits, demo, log = ({}, {}, [])
    if os.path.isdir(a.clinical):
        visits, demo, log = load_clinical(a.clinical)
    print("임상 CSV:", *(log or ["(없음) -> 나이만 out/oasis3_sessions_meta.csv 에서"]), sep="\n  ")
    meta_age = {}
    mp = os.path.join(HERE, "out", "oasis3_sessions_meta.csv")
    if os.path.exists(mp):
        meta_age = {m["session"]: _num(m["age"]) for m in csv.DictReader(open(mp))}

    for r in rows:
        s, d = r["subject"], r["days"]
        age = None
        ae = _num(demo.get(s, {}).get("age_entry"))
        if ae is not None:
            age = ae + d / 365.25
        if age is None:
            av, _ = nearest(visits.get(s), d, "age_visit")
            age = av
        if age is None:
            age = meta_age.get(r["session"])
        r["age"] = age
        for k in ("cdr", "cdr_sb", "mmse"):
            v, gap = nearest(visits.get(s), d, k)
            r[k] = v
            if k == "cdr":
                r["cdr_gap_days"] = gap
        r["sex"] = demo.get(s, {}).get("sex")
        r["educ"] = _num(demo.get(s, {}).get("educ"))
        r["log_wmh"] = float(np.log1p(r["wmh_ml"]))
        r["log_wmh_pct"] = float(np.log(r["wmh_pct_brain"] + 1e-3))

    # 한 사람이 여러 세션이면 단면 분석에는 첫 세션만 (같은 사람이 여러 번 세어지면 p 가 거짓으로 작아진다)
    first = {}
    for r in sorted(rows, key=lambda r: r["days"]):
        first.setdefault(r["subject"], r)
    cs = list(first.values())
    col = lambda k: [np.nan if r.get(k) is None else r[k] for r in cs]   # noqa: E731

    res = dict(n_sessions=len(rows), n_subjects=len(cs),
               n_with_age=int(np.isfinite(col("age")).sum()),
               n_with_cdr=int(np.isfinite(col("cdr")).sum()),
               n_with_mmse=int(np.isfinite(col("mmse")).sum()),
               scanners={s: sum(r["scanner"] == s for r in cs) for s in sorted({r["scanner"] for r in cs})},
               wmh_ml=dict(median=float(np.median(col("wmh_ml"))),
                           iqr=[float(np.percentile(col("wmh_ml"), 25)),
                                float(np.percentile(col("wmh_ml"), 75))]))

    # Q1 나이
    res["Q1_age"] = dict(wmh=spear(col("age"), col("wmh_pct_brain")),
                         pv=spear(col("age"), col("pv_ml")), deep=spear(col("age"), col("deep_ml")))
    # Q2 인지
    cdr = np.array(col("cdr"), float)
    w = np.array(col("wmh_pct_brain"), float)
    res["Q2_cognition"] = dict(
        cdr_rho=spear(col("cdr"), col("wmh_pct_brain")),
        mmse_rho=spear(col("mmse"), col("wmh_pct_brain")),
        impaired_vs_cdr0=mwu(w[cdr >= 0.5], w[cdr == 0]))   # auc = P(저하군 WMH > 정상군 WMH)
    # Q3 나이 통제
    res["Q3_age_controlled"] = dict(
        cdr=partial_spear(col("cdr"), col("wmh_pct_brain"), col("age")),
        mmse=partial_spear(col("mmse"), col("wmh_pct_brain"), col("age")))
    # Q4 위치
    res["Q4_location"] = {loc: dict(cdr=partial_spear(col("cdr"), col(f"{loc}_ml"), col("age")),
                                    mmse=partial_spear(col("mmse"), col(f"{loc}_ml"), col("age")))
                          for loc in ("pv", "deep")}
    # Q5 대비, 스캐너 교란
    sc = [r["scanner"] for r in cs]
    groups = {s: [r["wmh_pct_brain"] for r in cs if r["scanner"] == s] for s in set(sc)}
    big = [g for g in groups.values() if len(g) >= 5]
    res["Q5_confound"] = dict(
        contrast_vs_wmh=spear(col("flair_contrast"), col("wmh_pct_brain")),
        contrast_vs_wmh_age_controlled=partial_spear(col("flair_contrast"), col("wmh_pct_brain"), col("age")),
        sigma_vs_wmh=spear(col("nawm_sigma"), col("wmh_pct_brain")),
        scanner_kruskal=(dict(p=float(stats.kruskal(*big).pvalue), groups=len(big))
                         if len(big) >= 2 else dict(note="스캐너당 5명 이상인 그룹이 2개 미만")),
        scanner_medians={s: float(np.median(g)) for s, g in groups.items()})
    # 스캐너 더미를 통제한 나이 효과 (스캐너마다 나이 분포가 다르면 교란)
    if len(big) >= 2:
        names = sorted(s for s, g in groups.items() if len(g) >= 5)[1:]
        dummies = [[1.0 if r["scanner"] == n else 0.0 for r in cs] for n in names]
        res["Q5_confound"]["age_scanner_controlled"] = partial_spear(col("age"), col("wmh_pct_brain"), *dummies)

    # Q6 종단
    by = {}
    for r in rows:
        by.setdefault(r["subject"], []).append(r)
    slopes = []
    for s, rs in by.items():
        rs = sorted(rs, key=lambda r: r["days"])
        if len(rs) < 2 or rs[-1]["days"] - rs[0]["days"] < 365:
            continue
        t = np.array([r["days"] for r in rs]) / 365.25
        v = np.array([r["wmh_ml"] for r in rs])
        b = float(np.polyfit(t, v, 1)[0]) if len(rs) > 2 else float((v[-1] - v[0]) / (t[-1] - t[0]))
        slopes.append(dict(subject=s, n=len(rs), years=float(t[-1] - t[0]), ml_per_year=b,
                           same_scanner=len({r["scanner"] for r in rs}) == 1,
                           cdr0=rs[0].get("cdr")))
    if slopes:
        sl = np.array([x["ml_per_year"] for x in slopes])
        ss = np.array([x["ml_per_year"] for x in slopes if x["same_scanner"]])
        res["Q6_longitudinal"] = dict(
            n_subjects=len(slopes), median_ml_per_year=float(np.median(sl)),
            frac_increasing=float((sl > 0).mean()),
            same_scanner=dict(n=len(ss), median=float(np.median(ss)) if len(ss) else None,
                              frac_increasing=float((ss > 0).mean()) if len(ss) else None),
            wilcoxon_vs_0=(dict(p=float(stats.wilcoxon(sl).pvalue)) if len(sl) >= MIN_N
                           else dict(note=f"n<{MIN_N}")))
    else:
        res["Q6_longitudinal"] = dict(note="1년 이상 간격으로 두 번 이상 찍힌 사람이 아직 없음 (batch3 를 받으면 생김)")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=2)
    keys = ["session", "subject", "days", "age", "scanner", "cdr", "cdr_gap_days", "mmse", "sex", "educ",
            "wmh_ml", "pv_ml", "deep_ml", "wmh_pct_brain", "brain_ml", "flair_contrast", "nawm_sigma", "seg_used"]
    outdir = os.path.dirname(os.path.abspath(a.out))
    with open(os.path.join(outdir, "oasis3_merged.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in sorted(rows, key=lambda r: (r["subject"], r["days"])):
            wr.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k)) for k in keys})
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if len(cs) >= MIN_N:
        figure(cs, os.path.join(outdir, "figs", "oasis3_clinical.png"))


def figure(cs, dest):
    import sys
    sys.path.insert(0, HERE)
    from wmh import viz
    viz.apply_style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    scs = sorted({r["scanner"] for r in cs})
    for i, s in enumerate(scs):
        rr = [r for r in cs if r["scanner"] == s and r.get("age") is not None]
        axes[0].scatter([r["age"] for r in rr], [r["wmh_pct_brain"] for r in rr], s=14,
                        color=viz.SERIES[i % len(viz.SERIES)], alpha=0.75, label=s, linewidths=0)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="나이 (세)", ylabel="WMH (% 뇌 부피, 로그)", title="Q1 나이")
    axes[0].legend(fontsize=7, frameon=False)
    lv = [0.0, 0.5, 1.0, 2.0]
    data = [[r["wmh_pct_brain"] for r in cs if r.get("cdr") == c] for c in lv]
    keep = [(c, d) for c, d in zip(lv, data) if len(d)]
    if keep:
        lab = [f"CDR {c:g}\n(n={len(d)})" for c, d in keep]
        try:
            axes[1].boxplot([d for _, d in keep], tick_labels=lab, showfliers=False)
        except TypeError:                                   # matplotlib < 3.9
            axes[1].boxplot([d for _, d in keep], labels=lab, showfliers=False)
        axes[1].set_yscale("log")
    axes[1].set(title="Q2 CDR 별 WMH", ylabel="WMH (% 뇌 부피)")
    rr = [r for r in cs if r.get("mmse") is not None]
    axes[2].scatter([r["mmse"] for r in rr], [r["wmh_pct_brain"] for r in rr], s=14,
                    color=viz.SERIES[0], alpha=0.7, linewidths=0)
    axes[2].set_yscale("log")
    axes[2].set(xlabel="MMSE", title="Q2 MMSE")
    fig.tight_layout()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    print("->", dest)


if __name__ == "__main__":
    main()
