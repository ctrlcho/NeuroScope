"""드라이브에 쌓인 결과를 모아 검증, 신뢰도 표시, 임상 관계, 종단 변화를 요약한다."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .colab_runner import _paths, collect

CDR_COLORS = {0.0: "tab:blue", 0.5: "tab:orange", 1.0: "tab:red", 2.0: "tab:purple"}
METRICS = [("evans_index", "Evans Index"), ("ventricle_volume_ml", "뇌실 부피(mL)"),
           ("ventricle_ratio_pct", "뇌실/뇌마스크(%)"), ("ventricle_pct_eTIV", "뇌실/eTIV(%)")]


def _sp(x, y):
    ok = ~(pd.isna(x) | pd.isna(y))
    if ok.sum() < 5:
        return float("nan"), float("nan"), int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return r, p, int(ok.sum())


def _safe_p(fn, *groups, **kw):
    try:
        return fn(*groups, **kw).pvalue
    except ValueError:
        return float("nan")


def _auc(df, col, neg, pos):
    d = df[df.CDR.isin(neg + pos)].dropna(subset=[col])
    y = d.CDR.isin(pos).astype(int)
    if y.nunique() < 2:
        return float("nan"), len(d)
    return roc_auc_score(y, d[col]), len(d)


def validation_summary(df, log):
    if "dice_vs_synthseg" not in df:
        log("\n[1] SynthSeg 검증: 실행하지 않음")
        return
    v = df.dropna(subset=["dice_vs_synthseg"]).copy()
    if v.empty:
        log("SynthSeg 검증 결과 없음")
        return
    v["vol_ratio"] = v.ventricle_volume_ml / v.synthseg_ventricle_ml
    log("\n[1] SynthSeg 기준 검증")
    log(f"{'구분':<10}{'인원':>6}{'Dice 평균':>11}{'Dice 중앙':>11}{'부피비 중앙':>12}")
    groups = [("tuning", "튜닝"), ("heldout", "held-out"), ("new", "신규")]
    for key, name in groups + [(None, "전체")]:
        g = v if key is None else v[v.prior_role == key]
        if len(g):
            log(f"{name:<10}{len(g):>6}{g.dice_vs_synthseg.mean():>11.3f}{g.dice_vs_synthseg.median():>11.3f}{g.vol_ratio.median():>12.2f}")
    r, p, n = _sp(v.ventricle_volume_ml, v.synthseg_ventricle_ml)
    log(f"부피 순위 일치 (Spearman): rho={r:.3f} (n={n})")
    e = v.dropna(subset=["evans_index", "synthseg_evans_index"])
    if len(e) >= 5:
        r, p, n = _sp(e.evans_index, e.synthseg_evans_index)
        agree = ((e.evans_index > 0.3) == (e.synthseg_evans_index > 0.3)).mean()
        log(f"Evans Index 일치: rho={r:.3f}, 평균 절대오차={np.abs(e.evans_index - e.synthseg_evans_index).mean():.3f}, "
            f"0.3 기준 판정 일치 {agree * 100:.0f}% (n={n})")


def qc_summary(df, log):
    log("\n[2] 신뢰도 표시 (qc_flags)")
    log(f"확인 필요(needs_review): {int(df.needs_review.sum())} / {len(df)}")
    flags = df.qc_flags.fillna("").str.split(";").explode()
    flags = flags[flags != ""]
    for f, c in flags.value_counts().items():
        log(f"  {f}: {c}")
    v = df.dropna(subset=["dice_vs_synthseg"]) if "dice_vs_synthseg" in df else df.iloc[0:0]
    if len(v) and v.needs_review.any() and (~v.needs_review).any():
        log(f"Dice 평균: 표시 있음 {v[v.needs_review].dice_vs_synthseg.mean():.3f} "
            f"vs 표시 없음 {v[~v.needs_review].dice_vs_synthseg.mean():.3f}  (표시가 낮은 정확도를 잘 잡는지 확인)")


def headsize_summary(df, log):
    d = df.dropna(subset=["brain_mask_volume_ml", "eTIV"])
    if len(d) >= 5:
        r, p = stats.pearsonr(d.brain_mask_volume_ml, d.eTIV)
        log(f"\n[3] 머리 크기 보정: 뇌 마스크 부피 vs OASIS eTIV Pearson r={r:.3f} (n={len(d)})")


def clinical_summary(df, log, fig_dir):
    f = df[df.first_visit].copy()
    log(f"\n[4] 임상 변수와의 관계 (첫 방문 {len(f)}명, CDR 분포 {f.CDR.value_counts().sort_index().to_dict()})")
    cols = METRICS + ([("synthseg_ventricle_ml", "SynthSeg 부피(mL)")] if "synthseg_ventricle_ml" in f else [])
    log(f"{'지표':<18}{'vs nWBV':>18}{'vs CDR':>18}{'vs 나이':>18}")
    for col, name in cols:
        parts = []
        for var in ("nWBV", "CDR", "Age"):
            r, p, n = _sp(f[col], f[var])
            parts.append(f"{r:+.2f} (p={p:.3f})")
        log(f"{name:<18}" + "".join(f"{s:>18}" for s in parts))

    log("\nCDR별 평균 (Kruskal-Wallis)")
    for col, name in METRICS:
        groups = [g[col].dropna() for _, g in f.groupby("CDR")]
        means = f.groupby("CDR")[col].mean().round(3).to_dict()
        p = _safe_p(stats.kruskal, *groups) if len(groups) >= 2 and all(len(g) > 1 for g in groups) else float("nan")
        log(f"  {name}: {means}  p={p:.4f}")

    log("\n구분력 (AUC, 0.5=무작위, 1=완벽)")
    for col, name in METRICS:
        a1, n1 = _auc(f, col, [0.0], [0.5, 1.0, 2.0])
        a2, n2 = _auc(f, col, [0.0], [1.0, 2.0])
        log(f"  {name}: 정상 vs CDR≥0.5 = {a1:.3f} (n={n1}) | 정상 vs CDR≥1 = {a2:.3f} (n={n2})")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].scatter(f.nWBV, f.evans_index, c=f.CDR.map(CDR_COLORS), s=25)
    ax[0].axhline(0.3, color="gray", ls="--", lw=1)
    r, p, n = _sp(f.evans_index, f.nWBV)
    ax[0].set_title(f"Evans Index vs nWBV (rho={r:.2f}, p={p:.3g}, n={n})")
    ax[0].set_xlabel("nWBV (lower = more atrophy)")
    ax[0].set_ylabel("Evans Index")
    order = sorted(f.CDR.dropna().unique())
    ax[1].boxplot([f[f.CDR == c].ventricle_ratio_pct.dropna() for c in order])
    ax[1].set_xticks(range(1, len(order) + 1))
    ax[1].set_xticklabels([f"CDR {c:g}" for c in order])
    ax[1].set_title("Ventricle / brain mask (%) by CDR")
    ax[1].set_ylabel("Ventricle ratio (%)")
    for c, col in CDR_COLORS.items():
        ax[0].scatter([], [], c=col, label=f"CDR {c:g}")
    ax[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "clinical_first_visit.png"), dpi=130)
    plt.close(fig)


def longitudinal_summary(df, log, fig_dir, out_csv):
    d = df.dropna(subset=["ventricle_ratio_pct", "MR Delay"]).sort_values(["Subject ID", "Visit"])
    rows = []
    for sid, g in d.groupby("Subject ID"):
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[-1]
        years = (b["MR Delay"] - a["MR Delay"]) / 365.25
        if years <= 0:
            continue
        rows.append({
            "Subject ID": sid, "Group": a["Group"], "n_visits": len(g), "years": years,
            "CDR_first": a["CDR"], "CDR_last": b["CDR"],
            "ratio_first": a["ventricle_ratio_pct"], "ratio_last": b["ventricle_ratio_pct"],
            "ratio_change_per_year": (b["ventricle_ratio_pct"] - a["ventricle_ratio_pct"]) / years,
            "ratio_pct_change_per_year": 100.0 * (b["ventricle_ratio_pct"] / a["ventricle_ratio_pct"] - 1) / years,
            "evans_change_per_year": (b["evans_index"] - a["evans_index"]) / years,
        })
    lon = pd.DataFrame(rows)
    if lon.empty:
        log("\n[5] 종단 분석: 2회 이상 방문이 처리된 대상자가 아직 없음")
        return
    lon.to_csv(out_csv, index=False)
    log(f"\n[5] 종단 분석 (예비): 2회 이상 방문 처리된 {len(lon)}명, 평균 추적 {lon.years.mean():.1f}년")
    log("그룹별 연간 뇌실 비율 증가율 (%/년, 중앙값)")
    for grp, g in lon.groupby("Group"):
        log(f"  {grp:<12} n={len(g):>3}  {g.ratio_pct_change_per_year.median():+.2f} %/년  "
            f"(Evans {g.evans_change_per_year.median():+.4f}/년)")
    groups = [g.ratio_pct_change_per_year.dropna() for _, g in lon.groupby("Group")]
    if len(groups) >= 2 and all(len(g) > 1 for g in groups):
        log(f"  그룹 간 차이 Kruskal-Wallis p={_safe_p(stats.kruskal, *groups):.4f}")
    nd, cv = lon[lon.Group == "Nondemented"], lon[lon.Group == "Converted"]
    if len(nd) > 1 and len(cv) > 1:
        p = _safe_p(stats.mannwhitneyu, cv.ratio_pct_change_per_year, nd.ratio_pct_change_per_year, alternative="greater")
        log(f"  Converted가 Nondemented보다 빨리 커지는가 (Mann-Whitney 단측): p={p:.4f}")

    order = [g for g in ("Nondemented", "Converted", "Demented") if g in set(lon.Group)]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.boxplot([lon[lon.Group == g].ratio_pct_change_per_year for g in order])
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order)
    ax.axhline(0, color="gray", lw=1)
    ax.set_ylabel("Ventricle ratio change (%/year)")
    ax.set_title("Annual ventricle enlargement by group")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "longitudinal_by_group.png"), dpi=130)
    plt.close(fig)


def summarize(drive_dir, log=print):
    p = _paths(drive_dir)
    df = collect(drive_dir)
    if df.empty:
        log("아직 결과가 없습니다.")
        return df
    n_err = len([f for f in os.listdir(p["errors"]) if f.endswith(".txt")])
    log(f"결과 {len(df)}개 (첫 방문 {int(df.first_visit.sum())}, 추가 방문 {int((~df.first_visit).sum())}), 실패 기록 {n_err}개")
    log(f"저장: {os.path.join(p['root'], 'module_c_results.csv')}")
    validation_summary(df, log)
    qc_summary(df, log)
    headsize_summary(df, log)
    clinical_summary(df, log, p["figures"])
    longitudinal_summary(df, log, p["figures"], os.path.join(p["root"], "module_c_longitudinal.csv"))
    log(f"\n그림 저장: {p['figures']}")
    return df
