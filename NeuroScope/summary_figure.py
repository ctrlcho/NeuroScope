import json
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

FONTS = ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic"]
INK, MUTED, LINE, BG = "#1f2328", "#6b7280", "#d0d7de", "#ffffff"
GOOD, WARN, BAD, OFF = "#2e7d4f", "#b7791f", "#c0392b", "#9ca3af"
ZONES = [(-3.0, 1.0, "#e8f3ec", "정상 범위"), (1.0, 1.645, "#fdf3dc", "경계"), (1.645, 4.0, "#fbe4e2", "범위 밖")]
Z_MIN, Z_MAX = -3.0, 4.0
NEAR_CUTOFF_HALF_WIDTH = 0.43
ROWS = [("hippocampus", "해마", "low"), ("wmh", "백질 병변(WMH)", "high"), ("ventricle", "뇌실", "high")]
MODULE = {"hippocampus": "A_hippocampus", "wmh": "B_wmh", "ventricle": "C_ventricle"}


def color_of(s: dict) -> str:
    if not s.get("usable", True) or s.get("z") is None:
        return OFF
    if s["status"] == "정상 범위":
        return GOOD
    if s["status"] == "경계":
        return WARN
    return BAD


def bad_z(s: dict, worse: str) -> float:
    return -s["z"] if worse == "low" else s["z"]


def rank_text(s: dict) -> str:
    p = s["percentile"]
    if p < 50:
        return f"정상인 중 하위 {max(p, 1):.0f}%"
    return f"정상인 중 상위 {max(100 - p, 1):.0f}%"


def expected(v, fmt: str) -> str:
    return f" (예상 {v:{fmt}})" if v is not None else ""


def details(rep: dict, key: str) -> tuple:
    if key == "hippocampus":
        h, n = rep["A_hippocampus"]["hippocampus"], rep["A_hippocampus"].get("normative") or {}
        return (f"{h['total_mm3']:,} mm³{expected(n.get('expected_mm3'), ',.0f')}",
                f"좌 {h['left_mm3']:,} / 우 {h['right_mm3']:,} mm³ / 비대칭 {h['asymmetry_pct']:+.1f}%")
    if key == "wmh":
        w, n = rep["B_wmh"]["wmh"], rep["B_wmh"].get("normative") or {}
        return (f"{w['lesion_volume_ml']:.1f} mL{expected(n.get('expected'), '.1f')}",
                f"뇌실 주위 {w['pv_volume_ml']:.1f} / 심부 {w['deep_volume_ml']:.1f} mL / {w['lesion_count']}개")
    c = rep["C_ventricle"]
    return (f"{c['ventricle_volume_ml']:.1f} mL{expected((c.get('normative') or {}).get('expected'), '.1f')}",
            f"뇌 대비 {c['ventricle_ratio_pct']:.2f}% / Evans index {c['evans_index']:.2f}")


def draw_position(ax, summ: dict) -> None:
    n = len(ROWS)
    for lo, hi, color, label in ZONES:
        ax.axvspan(lo, hi, color=color, zorder=0)
        ax.text((lo + hi) / 2, n - 0.35, label, ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.axvline(0, color=LINE, lw=1, zorder=1)
    for i, (key, name, worse) in enumerate(ROWS):
        s, y = summ[key], n - 1 - i
        ax.hlines(y, Z_MIN, Z_MAX, color=LINE, lw=1, zorder=1)
        if s.get("z") is None or not s.get("usable", True):
            ax.text(0.5, y, "정상 비교 불가" if s.get("usable", True) else "결과 사용 불가", ha="center",
                    va="center", fontsize=10, color=OFF, zorder=3, bbox=dict(fc=BG, ec="none", pad=3))
            continue
        zb = max(Z_MIN, min(Z_MAX, bad_z(s, worse)))
        if s.get("near_cutoff"):
            ax.hlines(y, zb - NEAR_CUTOFF_HALF_WIDTH, zb + NEAR_CUTOFF_HALF_WIDTH, color=color_of(s),
                      lw=7, alpha=0.25, zorder=2)
        ax.plot(zb, y, "o", ms=13, color=color_of(s), zorder=3)
        ax.text(zb, y + 0.27, f"z {s['z']:+.2f}", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels([name.split("(")[0] if key != "wmh" else "WMH" for key, name, _ in reversed(ROWS)],
                       fontsize=12, color=INK)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlim(Z_MIN, Z_MAX)
    ax.set_xlabel("오른쪽일수록 나쁨 (해마는 작을수록 나쁘므로 부호를 뒤집어 표시)", fontsize=9.5, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("정상인 대비 위치 (같은 나이, 성별, 머리 크기)", loc="left", fontsize=12, color=INK,
                 weight="bold", pad=10)


def draw_cards(ax, rep: dict) -> None:
    ax.axis("off")
    ax.set_title("지표별 결과", loc="left", fontsize=12, color=INK, weight="bold", pad=10)
    summ, y = rep["summary"], 0.97
    for key, name, _ in ROWS:
        s = summ[key]
        ax.add_patch(FancyBboxPatch((0.0, y - 0.29), 1.0, 0.28, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    fc=BG, ec=LINE, lw=1, transform=ax.transAxes))
        ax.text(0.04, y - 0.045, name, fontsize=11, color=INK, weight="bold", transform=ax.transAxes, va="top")
        measured = s.get("usable", True) and rep.get(MODULE[key]) is not None
        ok = measured and s.get("z") is not None
        label = s["status"] if ok else ("정상 비교 불가" if measured else "사용 불가")
        ax.text(0.96, y - 0.045, label, fontsize=11, color=color_of(s),
                weight="bold", ha="right", transform=ax.transAxes, va="top")
        if measured:
            main, sub = details(rep, key)
            ax.text(0.04, y - 0.12, main + (f", {rank_text(s)}" if ok else ""), fontsize=9.5, color=INK,
                    transform=ax.transAxes, va="top")
            ax.text(0.04, y - 0.19, sub, fontsize=8.5, color=MUTED, transform=ax.transAxes, va="top")
        y -= 0.325


def draw_composite(ax, summ: dict) -> None:
    ax.axis("off")
    ax.set_title("종합 점수", loc="left", fontsize=12, color=INK, weight="bold", pad=10)
    comp = summ.get("composite")
    if comp is None:
        ax.add_patch(FancyBboxPatch((0.0, 0.42), 1.0, 0.4, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    fc="#f6f8fa", ec=LINE, lw=1, ls="--", transform=ax.transAxes))
        ax.text(0.5, 0.62, summ.get("composite_note", "종합 점수 없음"), ha="center", va="center",
                fontsize=10.5, color=MUTED, transform=ax.transAxes)
    else:
        p = comp["percentile"]
        ax.add_patch(FancyBboxPatch((0.0, 0.55), 1.0, 0.14, boxstyle="square,pad=0", fc="#eef1f4", ec="none",
                                    transform=ax.transAxes))
        ax.add_patch(FancyBboxPatch((0.0, 0.55), p / 100, 0.14, boxstyle="square,pad=0", fc="#4b6cb7", ec="none",
                                    transform=ax.transAxes))
        ax.text(min(max(p / 100, 0.12), 0.88), 0.74, f"{comp['status']}, {rank_text(comp)}", ha="center",
                fontsize=10, color=color_of({"usable": True, **comp}), weight="bold", transform=ax.transAxes)
        ax.text(0.0, 0.47, textwrap.fill(summ.get("composite_note", ""), 58), fontsize=8.5, color=MUTED,
                transform=ax.transAxes, va="top", linespacing=1.4)
    ax.text(0.0, 0.25, "판정 기준\n" + summ["status_rule"].replace(" / ", "\n"), fontsize=8.5, color=MUTED,
            transform=ax.transAxes, va="top", linespacing=1.5)


def draw_findings(ax, rep: dict) -> None:
    ax.axis("off")
    summ = rep["summary"]
    ax.set_title("소견", loc="left", fontsize=12, color=INK, weight="bold", pad=10)
    lines = ([(summ["headline"], INK, "bold")] if summ.get("headline") else [])
    lines += ([(f"• {f}", INK, "normal") for f in summ.get("findings", [])]
              + [(f"⚠ {w}", WARN, "normal") for w in summ.get("warnings", [])]
              + [(f"참고: {n}", MUTED, "normal") for n in summ.get("notes", [])])
    w_in = ax.get_position().width * ax.figure.get_figwidth()
    h_in = ax.get_position().height * ax.figure.get_figheight()
    for size in (10, 9, 8):
        lh = size * 1.35 / 72 / h_in
        items = [(textwrap.fill(t, int(w_in * 72 / (size * 0.75))), c, w) for t, c, w in lines]
        if sum((t.count("\n") + 1.4) * lh for t, _, _ in items) <= 0.56:
            break
    else:
        keep, used = [], 1.4 * lh
        for it in items:
            used += (it[0].count("\n") + 1.4) * lh
            if used > 0.56:
                break
            keep.append(it)
        items = keep + [(f"… 외 {len(items) - len(keep)}개 더 (result.json 참고)", MUTED, "normal")]
    y = 0.93
    for text, color, weight in items:
        ax.text(0.0, y, text, fontsize=size, color=color, weight=weight, transform=ax.transAxes, va="top",
                linespacing=1.35)
        y -= (text.count("\n") + 1.4) * lh
    refs = [((rep.get(k) or {}).get("normative") or {}).get("reference") or "결과 없음"
            for k in ("A_hippocampus", "B_wmh", "C_ventricle")]
    ax.text(0.0, 0.02, "기준표  해마: " + refs[0] + "\n            WMH: " + refs[1] + "\n            뇌실: " + refs[2]
            + "\n진단 도구가 아닙니다. 최종 판단은 진단자가 합니다.",
            fontsize=8, color=MUTED, transform=ax.transAxes, va="bottom", linespacing=1.5)


def set_font() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in FONTS if f in names] + ["DejaVu Sans"]


def render(rep: dict, dest: str) -> None:
    set_font()
    subj = rep["subject"]
    age = f"{int(subj['age'])}세" if subj.get("age") is not None else "나이 미상"
    fig = plt.figure(figsize=(12.5, 7.6), facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1.3, 1], hspace=0.42, wspace=0.16,
                          left=0.07, right=0.97, top=0.82, bottom=0.05)
    fig.text(0.07, 0.95, "뇌 MRI 다중 지표 결과지", fontsize=17, color=INK, weight="bold")
    sex = {"F": "여성", "M": "남성"}.get(subj.get("sex"), "성별 미상")
    fig.text(0.07, 0.91, f"{subj['id']}, {age} {sex}, 장비 {subj.get('scanner') or '미상'}",
             fontsize=10.5, color=MUTED)
    draw_position(fig.add_subplot(gs[0, 0]), rep["summary"])
    draw_cards(fig.add_subplot(gs[0, 1]), rep)
    draw_composite(fig.add_subplot(gs[1, 0]), rep["summary"])
    draw_findings(fig.add_subplot(gs[1, 1]), rep)
    fig.savefig(dest, dpi=160, facecolor=BG)


if __name__ == "__main__":
    render(json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2])
