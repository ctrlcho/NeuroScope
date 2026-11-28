"""모듈 A 해마 리포트: T1 파일 하나 → 해마 부피, 정상 대비 백분위, 좌우 비대칭, 신뢰도 경고, 단면 그림

    from hippo import analyze
    rep = analyze("t1.nii.gz", age=74, sex="F", out_dir="out/", scanner="TrioTim")   # rep: dict (report.json과 같은 내용)

    python -m hippo.hippo_report t1.nii.gz 74 F out/ TrioTim        # module-a 폴더에서 명령줄로 (장비 이름은 생략 가능)

처리 순서: 불러오기(io_t1) → 해마 위치 추정(아틀라스 5명) → U-Net 분할(OASIS 추가 학습 5개 앙상블, 44×60×44 상자)
          → 두개내 부피(아틀라스 10명, 뇌 주변 닮음 정합) → 정상 기준표(OASIS-3 정상 3T + TrioTim 여부 항, 2026-11-11) → 신뢰도 점검 → 그림
연구용 시제품이며 진단 도구가 아님.
"""
import sys, os, json, time
import numpy as np, torch
from scipy import stats, ndimage as ndi
from . import config, apply_oasis as A
from .loc_cache import locate_all, combine
from .seg_auto import seg_side, box_slices, cut, unflip, BOX2
from .icv_est import estimate_icv_brain
from .io_t1 import load_t1

_M = None


def models():
    global _M
    if _M is None: _M = A.load_models()
    return _M


@torch.no_grad()
def final_seg(I, cc, side, ms):
    """고른 중심의 44×60×44 상자에서 앙상블 분할 + 모델 간 일치도 등 품질 지표"""
    flip = side == "R"; _, sl = box_slices(I.shape, cc, BOX2); x = cut(I, sl, flip)
    xin, src, dst = A.prep(x); t = torch.from_numpy(xin)[None, None]
    probs = [torch.softmax(m(t), 1)[0].numpy() for m in ms]
    mean = np.mean(probs, 0); lab = np.zeros(x.shape, np.int64); lab[src] = mean.argmax(0)[dst]
    per = []
    for p in probs:
        f = np.zeros(x.shape, bool); f[src] = (p.argmax(0) > 0)[dst]; per.append(f)
    dices = [A.dice(per[i], per[j]) for i in range(len(per)) for j in range(i + 1, len(per))] or [np.nan]
    conf = np.zeros(x.shape, np.float32); conf[src] = mean.max(0)[dst]
    lab = unflip(lab, flip); conf = unflip(conf, flip); hip = lab > 0
    cl, n = ndi.label(hip); sizes = ndi.sum(hip, cl, range(1, n + 1)) if n else np.array([0])
    M = np.zeros(I.shape, np.int8); M[sl] = lab
    q = dict(vol_mm3=int(hip.sum()), head_mm3=int((lab == 1).sum()), body_mm3=int((lab == 2).sum()),
             n_components=int(n), largest_frac=float(sizes.max() / max(hip.sum(), 1)),
             model_agreement=float(np.mean(dices)), mean_confidence=float(conf[hip].mean()) if hip.any() else 0.0,
             touches_box=bool(hip[0].any() or hip[-1].any() or hip[:, 0].any() or hip[:, -1].any() or hip[:, :, 0].any() or hip[:, :, -1].any()))
    return M, q


def is_trio(scanner):
    """장비 이름(DICOM/BIDS ManufacturersModelName)이 Siemens TrioTim이면 True. 모르면(None) False, OASIS-3 기록 없음 세션 대부분이 Biograph 촬영 설정"""
    return bool(scanner) and "trio" in str(scanner).lower()


def normative(vol, age, sexM, icv, m, trio=0):
    x = [1.0, age, sexM, icv, trio][:len(m["coef"])]
    pred = float(np.dot(m["coef"], x))
    z = (vol - pred) / m["sd"]
    return float(z), float(stats.norm.cdf(z) * 100), float(pred)


def interpret(z):
    if z is None: return "기준표 적용 불가 (나이와 성별 필요)"
    if z >= -1.0: return "정상 범위"
    if z >= -1.645: return "경계 (나이와 성별이 같은 정상인 하위 16% 이내)"
    return "위축 의심 (나이와 성별이 같은 정상인 하위 5% 미만)"


def qc_flags(res, icv_spread, info, rules):
    """→ (경고, 참고, 사용 가능 여부). OASIS-3 818명 점검(2026-11-02): 분할 실패 경고 2종은 실패 3명을 정확히 잡음 → 결과 사용 금지.
    위치 보정, 아틀라스 퍼짐, 상자 경계는 실제 부피 오차와 무관 → 경고에서 참고로 내림"""
    fail, f, notes = [], list(info["warnings"]), []
    for s, name in (("L", "왼쪽"), ("R", "오른쪽")):
        r = res[s]
        if r["largest_frac"] < rules["largest_frac"]: fail.append(f"{name} 분할이 조각남(가장 큰 덩어리 {r['largest_frac']*100:.0f}%)")
        if r["model_agreement"] < rules["model_agreement"]: fail.append(f"{name} 모델 5개의 분할이 서로 다름(일치도 {r['model_agreement']:.2f})")
        if r["spread_mm"] > rules["spread_mm"]: notes.append(f"{name} 해마 위치 추정이 아틀라스마다 크게 다름({r['spread_mm']:.0f}mm)")
        if r["shift_mm"] > rules["shift_mm"]: notes.append(f"{name} 해마 위치를 크게 보정함({r['shift_mm']:.0f}mm)")
        if r["touches_box"]: notes.append(f"{name} 분할이 자르기 상자 경계에 닿음")
    if icv_spread > rules["icv_spread"]: f.append(f"머리 크기 추정이 불안정(아틀라스 간 차이 {icv_spread*100:.0f}%)")
    return fail + f, notes, not fail


def _korean_font(plt, fm):
    f = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(f):
        fm.fontManager.addfont(f); plt.rcParams["font.family"] = "Noto Sans CJK JP"
    else:
        names = {f.name for f in fm.fontManager.ttflist}
        plt.rcParams["font.family"] = next((n for n in ["Malgun Gothic", "AppleGothic", "NanumGothic"] if n in names), "sans-serif")
    plt.rcParams["axes.unicode_minus"] = False


def figure(I, M, res, rep, path, norm, age, sexM, icv, trio=0):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm, textwrap
    _korean_font(plt, fm)
    fig = plt.figure(figsize=(14, 7.5)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9]); half = M.shape[0] // 2
    for j, s in enumerate("LR"):
        side_mask = M > 0
        side_mask[half:] = False if s == "L" else side_mask[half:]
        if s == "R": side_mask[:half] = False
        c = np.round(np.argwhere(side_mask).mean(0)).astype(int) if side_mask.any() else np.array(I.shape) // 2
        x0, y0, z0 = c; xs, ys, zs = slice(max(x0 - 45, 0), x0 + 45), slice(max(y0 - 45, 0), y0 + 45), slice(max(z0 - 40, 0), z0 + 40)
        for k, (img, msk, t) in enumerate([(I[xs, y0, zs], side_mask[xs, y0, zs], "관상면"), (I[x0, ys, zs], side_mask[x0, ys, zs], "시상면")]):
            a = fig.add_subplot(gs[0, 2 * j + k]); a.imshow(img.T, origin="lower", cmap="gray"); a.contour(msk.T, [0.5], colors="r", linewidths=1)
            a.set_title(f"{'왼쪽' if s == 'L' else '오른쪽'} 해마 {t}\n{res[s]['vol_mm3']:,} mm³", fontsize=10); a.set_xticks([]); a.set_yticks([])
    a = fig.add_subplot(gs[1, :2]); a.axis("off"); n = rep["normative"]
    lines = [f"해마 부피: 왼쪽 {res['L']['vol_mm3']:,} / 오른쪽 {res['R']['vol_mm3']:,} / 합계 {rep['hippocampus']['total_mm3']:,} mm³",
             f"좌우 비대칭: {rep['hippocampus']['asymmetry_pct']:+.1f}% (+: 왼쪽이 큼)", f"두개내 부피(추정): {rep['icv']['cm3']:.0f} cm³"]
    if n.get("z") is not None: lines.append(f"정상 대비: z = {n['z']:+.2f}, 백분위 {n['percentile']:.0f}%")
    lines += [f"판정: {rep['interpretation']}" + (" (경계 근처, 다시 찍으면 바뀔 수 있음)" if n.get("near_cutoff") and rep["qc"]["usable"] else ""), "신뢰도: " + ("경고 없음" if rep["qc"]["ok"] else f"경고 {len(rep['qc']['flags'])}건, 직접 확인 권장")]
    lines += ["- " + x for x in rep["qc"]["flags"][:4]] + ["", "연구용 시제품, 진단 도구가 아님.", textwrap.fill(f"기준표: {n['reference']}", 60)]
    a.text(0, 1, "\n".join(lines), va="top", fontsize=11)
    if n.get("z") is not None:
        a = fig.add_subplot(gs[1, 2:]); ages = np.linspace(norm["age_range"][0], norm["age_range"][1], 50); m = norm["total"]
        mu = np.array([normative(0, a, sexM, icv, m, trio)[2] for a in ages])
        for zq, lab, st in [(0, "정상 평균(50%)", "-"), (-1.0, "하위 16%", "--"), (-1.645, "하위 5%", ":")]:
            a.plot(ages, mu + zq * m["sd"], st, color="gray", label=lab)
        a.fill_between(ages, mu - 1.645 * m["sd"], mu + 1.645 * m["sd"], color="gray", alpha=0.12)
        a.scatter([age], [rep["hippocampus"]["total_mm3"]], color="r", zorder=5, s=60, label="이 사람")
        a.set_xlabel("나이"); a.set_ylabel("해마 부피 좌+우 (mm³)"); a.legend(fontsize=9, loc="upper right")
        a.set_title(f"성별과 머리 크기가 같은 정상인 기준 (백분위 {n['percentile']:.0f}%)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=90); plt.close(fig)


def analyze(path, age=None, sex=None, out_dir=None, make_figure=True, return_mask=False, _exclude=None, scanner=None):
    """T1 파일 → 리포트 dict. scanner: 장비 이름(예: "TrioTim", "Biograph_mMR"), TrioTim이면 기준표의 장비 항을 씀, 모르면 None.
    _exclude: 평가용, 아틀라스로 쓰인 사람을 평가할 때 자기 자신을 아틀라스에서 뺌"""
    t0 = time.time(); I, info = load_t1(path); ms = models()
    cmb = combine(locate_all(I, exclude=_exclude)); res, M = {}, np.zeros(I.shape, np.int8)
    for s in "LR":
        o, cc = seg_side(I, cmb[s], s, ms)
        Ms, q = final_seg(I, cc, s, ms); M = np.where(Ms > 0, Ms, M)
        res[s] = dict(q, spread_mm=float(cmb[f"spread_{s}"]), shift_mm=float(o["shift"]))
    icvs = np.array([v for _, v in estimate_icv_brain(I, exclude=_exclude)])
    icv = float(np.median(icvs)); icv_spread = float((np.percentile(icvs, 75) - np.percentile(icvs, 25)) / icv)
    norm = json.load(open(config.NORM_PATH, encoding="utf-8"))
    rules = json.load(open(config.QC_PATH, encoding="utf-8"))
    L, R = res["L"]["vol_mm3"], res["R"]["vol_mm3"]; asym = 100 * (L - R) / ((L + R) / 2)
    sexM = None if sex is None else int(str(sex).upper().startswith("M")); trio = int(is_trio(scanner))
    nrm = {"reference": f"{norm.get('reference', 'OASIS-1 정상')} {norm['age_range'][0]}~{norm['age_range'][1]}세, n={norm['n_cn']}", "z": None,
           "scanner": scanner, "scanner_trio": bool(trio)}
    if age is not None and sexM is not None:
        z, pct, pred = normative(L + R, age, sexM, icv, norm["total"], trio)
        zl, pl, _ = normative(L, age, sexM, icv, norm["L"], trio); zr, pr, _ = normative(R, age, sexM, icv, norm["R"], trio)
        nrm.update(z=z, percentile=pct, expected_mm3=pred, z_left=zl, percentile_left=pl, z_right=zr, percentile_right=pr,
                   age_in_range=bool(norm["age_range"][0] <= age <= norm["age_range"][1]))
        if not nrm["age_in_range"]: info["warnings"].append(f"나이 {age}세는 기준표 범위({norm['age_range'][0]}~{norm['age_range'][1]}세) 밖, 백분위는 참고만")
        nrm["near_cutoff"] = bool(min(abs(z + 1.0), abs(z + 1.645)) < rules["retest_z_95"])
    a = norm["asym_cn"]; asym_flag = not (a["p2.5"] <= asym <= a["p97.5"])
    flags, notes, usable = qc_flags(res, icv_spread, info, rules)
    if usable and nrm.get("near_cutoff"):
        notes.append(f"판정 경계 근처(z {nrm['z']:+.2f}), 같은 날 다시 찍어도 판정이 바뀔 수 있음(재촬영 오차 z ±{rules['retest_z_95']})")
    rep = {"module": "A_hippocampus", "version": "0.3.2",
           "input": {k: info[k] for k in ("source", "format", "orig_shape", "orig_zooms", "orig_axes")} | {"resampled": info.get("resampled", False)},
           "subject": {"age": age, "sex": sex},
           "hippocampus": {"left_mm3": L, "right_mm3": R, "total_mm3": L + R,
                           "left_head_mm3": res["L"]["head_mm3"], "left_body_tail_mm3": res["L"]["body_mm3"],
                           "right_head_mm3": res["R"]["head_mm3"], "right_body_tail_mm3": res["R"]["body_mm3"],
                           "asymmetry_pct": round(asym, 1), "asymmetry_unusual": bool(asym_flag)},
           "icv": {"cm3": round(icv, 1), "method": "아틀라스 10명 확대 배율의 중앙값(뇌 주변, 닮음 정합)", "spread_pct": round(100 * icv_spread, 1)},
           "normative": nrm, "interpretation": interpret(nrm["z"]) if usable else "분할 실패 의심, 결과 사용 불가, 그림 확인 필요",
           "qc": {"ok": len(flags) == 0, "usable": usable, "flags": flags, "notes": notes, "metrics": res}, "runtime_s": None}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if make_figure:
            figure(I, M, res, rep, os.path.join(out_dir, "overlay.png"), norm, age, sexM, icv, trio); rep["figure"] = "overlay.png"
    rep["runtime_s"] = round(time.time() - t0, 1)
    if out_dir: json.dump(rep, open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return (rep, M) if return_mask else rep


if __name__ == "__main__":
    r = analyze(sys.argv[1], age=float(sys.argv[2]) if len(sys.argv) > 2 else None, sex=sys.argv[3] if len(sys.argv) > 3 else None,
                out_dir=sys.argv[4] if len(sys.argv) > 4 else None, scanner=sys.argv[5] if len(sys.argv) > 5 else None)
    print(json.dumps({k: r[k] for k in ("hippocampus", "icv", "normative", "interpretation", "runtime_s")}, ensure_ascii=False, indent=1))
    print("경고:", r["qc"]["flags"] or "없음")
