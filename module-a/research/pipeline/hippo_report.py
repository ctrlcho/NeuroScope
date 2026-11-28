"""모듈 A 해마 리포트: T1 파일 하나 → 해마 부피, 정상 대비 백분위, 좌우 비대칭, 신뢰도 경고, 단면 그림

    from hippo_report import analyze
    rep = analyze("t1.nii.gz", age=74, sex="F", out_dir="out/")   # rep: dict (report.json과 같은 내용)

처리 순서: 불러오기(io_t1) → 해마 위치 추정(아틀라스 5명) → U-Net 분할(5-fold 앙상블, 44×60×44 상자)
          → 두개내 부피(아틀라스 9명 확대 배율) → 정상 기준표(OASIS-1 정상 60~94세) → 신뢰도 점검 → 그림
연구용 시제품이며 진단 도구가 아님.
"""
import sys, os, json, time
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RESEARCH + "/oasis_apply", RESEARCH + "/norm", RESEARCH + "/pipeline"]
import numpy as np, torch
from scipy import stats, ndimage as ndi
import apply_oasis as A
from loc_cache import locate_all, combine
from seg_auto import seg_side, box_slices, cut, unflip, BOX2
from icv_est import estimate_icv
from io_t1 import load_t1

NORM_PATH = RESEARCH + "/norm/norm_model_final.json"
QC_PATH = RESEARCH + "/norm/qc_rules.json"
WEIGHTS = RESEARCH + "/finetune/ft_fold{}.pt"  # OASIS로 추가 학습한 5개 (기존 MSD만: A.W_DIR/unet_fold{}.pt)
_M = None

def models():
    global _M
    if _M is None: _M = A.load_models(WEIGHTS)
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
    dices = [A.dice(per[i], per[j]) for i in range(len(per)) for j in range(i + 1, len(per))] or [np.nan]  # 모델 1개면 일치도 없음
    conf = np.zeros(x.shape, np.float32); conf[src] = mean.max(0)[dst]
    lab = unflip(lab, flip); conf = unflip(conf, flip); hip = lab > 0
    cl, n = ndi.label(hip); sizes = ndi.sum(hip, cl, range(1, n + 1)) if n else np.array([0])
    M = np.zeros(I.shape, np.int8); M[sl] = lab
    q = dict(vol_mm3=int(hip.sum()), head_mm3=int((lab == 1).sum()), body_mm3=int((lab == 2).sum()),
             n_components=int(n), largest_frac=float(sizes.max() / max(hip.sum(), 1)),
             model_agreement=float(np.mean(dices)), mean_confidence=float(conf[hip].mean()) if hip.any() else 0.0,
             touches_box=bool(hip[0].any() or hip[-1].any() or hip[:, 0].any() or hip[:, -1].any() or hip[:, :, 0].any() or hip[:, :, -1].any()))
    return M, q

def normative(vol, age, sexM, icv, m):
    pred = m["coef"][0] + m["coef"][1] * age + m["coef"][2] * sexM + m["coef"][3] * icv
    z = (vol - pred) / m["sd"]
    return float(z), float(stats.norm.cdf(z) * 100), float(pred)

def interpret(z):
    if z is None: return "기준표 적용 불가 (나이와 성별 필요)"
    if z >= -1.0: return "정상 범위"
    if z >= -1.645: return "경계 (나이와 성별이 같은 정상인 하위 16% 이내)"
    return "위축 의심 (나이와 성별이 같은 정상인 하위 5% 미만)"

def qc_flags(res, icv_spread, info, rules):
    f = list(info["warnings"])
    for s, name in (("L", "왼쪽"), ("R", "오른쪽")):
        r = res[s]
        if r["spread_mm"] > rules["spread_mm"]: f.append(f"{name} 해마 위치 추정이 아틀라스마다 크게 다름({r['spread_mm']:.0f}mm)")
        if r["shift_mm"] > rules["shift_mm"]: f.append(f"{name} 해마 위치를 크게 보정함({r['shift_mm']:.0f}mm), 위치 확인 권장")
        if r["largest_frac"] < rules["largest_frac"]: f.append(f"{name} 분할이 조각남(가장 큰 덩어리 {r['largest_frac']*100:.0f}%)")
        if r["model_agreement"] < rules["model_agreement"]: f.append(f"{name} 모델 5개의 분할이 서로 다름(일치도 {r['model_agreement']:.2f})")
        if r["touches_box"]: f.append(f"{name} 분할이 자르기 상자 경계에 닿음, 해마 일부가 잘렸을 수 있음")
    if icv_spread > rules["icv_spread"]: f.append(f"머리 크기 추정이 불안정(아틀라스 간 차이 {icv_spread*100:.0f}%)")
    return f

def figure(I, M, res, rep, path, norm, age, sexM, icv):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"); plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig = plt.figure(figsize=(14, 7.5)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9]); half = M.shape[0] // 2
    for j, s in enumerate("LR"):
        side_mask = M > 0
        side_mask[half:] = False if s == "L" else side_mask[half:]
        if s == "R": side_mask[:half] = False
        c = np.round(np.argwhere(side_mask).mean(0)).astype(int) if side_mask.any() else np.array(I.shape) // 2
        x0, y0, z0 = c; xs, ys, zs = slice(max(x0 - 45, 0), x0 + 45), slice(max(y0 - 45, 0), y0 + 45), slice(max(z0 - 40, 0), z0 + 40)
        for k, (img, msk, t) in enumerate([(I[xs, y0, zs], side_mask[xs, y0, zs], "관상면"), (I[x0, ys, zs], side_mask[x0, ys, zs], "시상면")]):
            a = fig.add_subplot(gs[0, 2 * j + k]); a.imshow(img.T, origin="lower", cmap="gray"); a.contour(msk.T, [0.5], colors="r", linewidths=1)
            a.set_title(f"{'왼쪽' if s == 'L' else '오른쪽'} 해마 {t} | {res[s]['vol_mm3']:,} mm³", fontsize=10); a.set_xticks([]); a.set_yticks([])
    a = fig.add_subplot(gs[1, :2]); a.axis("off"); n = rep["normative"]
    lines = [f"해마 부피: 왼쪽 {res['L']['vol_mm3']:,} / 오른쪽 {res['R']['vol_mm3']:,} / 합계 {rep['hippocampus']['total_mm3']:,} mm³",
             f"좌우 비대칭: {rep['hippocampus']['asymmetry_pct']:+.1f}% (+: 왼쪽이 큼)", f"두개내 부피(추정): {rep['icv']['cm3']:.0f} cm³"]
    if n.get("z") is not None: lines.append(f"정상 대비: z = {n['z']:+.2f}, 백분위 {n['percentile']:.0f}%")
    lines += [f"판정: {rep['interpretation']}", "신뢰도: " + ("경고 없음" if rep["qc"]["ok"] else f"경고 {len(rep['qc']['flags'])}건, 직접 확인 권장")]
    lines += ["- " + x for x in rep["qc"]["flags"][:4]] + ["", "연구용 시제품, 진단 도구가 아님. 기준표: OASIS-1 정상 60~94세(1.5T 한 장비)"]
    a.text(0, 1, "\n".join(lines), va="top", fontsize=11)
    if n.get("z") is not None:
        a = fig.add_subplot(gs[1, 2:]); ages = np.linspace(norm["age_range"][0], norm["age_range"][1], 50); m = norm["total"]
        mu = m["coef"][0] + m["coef"][1] * ages + m["coef"][2] * sexM + m["coef"][3] * icv
        for zq, lab, st in [(0, "정상 평균(50%)", "-"), (-1.0, "하위 16%", "--"), (-1.645, "하위 5%", ":")]:
            a.plot(ages, mu + zq * m["sd"], st, color="gray", label=lab)
        a.fill_between(ages, mu - 1.645 * m["sd"], mu + 1.645 * m["sd"], color="gray", alpha=0.12)
        a.scatter([age], [rep["hippocampus"]["total_mm3"]], color="r", zorder=5, s=60, label="이 사람")
        a.set_xlabel("나이"); a.set_ylabel("해마 부피 좌+우 (mm³)"); a.legend(fontsize=9, loc="upper right")
        a.set_title(f"성별과 머리 크기가 같은 정상인 기준 (백분위 {n['percentile']:.0f}%)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=90); plt.close(fig)

def analyze(path, age=None, sex=None, out_dir=None, make_figure=True, return_mask=False, _exclude=None):
    """_exclude: 평가용, 아틀라스로 쓰인 사람을 평가할 때 자기 자신을 아틀라스에서 뺌"""
    t0 = time.time(); I, info = load_t1(path); ms = models()
    cmb = combine(locate_all(I, exclude=_exclude)); res, M = {}, np.zeros(I.shape, np.int8)
    for s in "LR":
        o, cc = seg_side(I, cmb[s], s, ms)
        Ms, q = final_seg(I, cc, s, ms); M = np.where(Ms > 0, Ms, M)
        res[s] = dict(q, spread_mm=float(cmb[f"spread_{s}"]), shift_mm=float(o["shift"]))
    icvs = np.array([v for _, v in estimate_icv(I, float(np.mean([cmb["L"][2], cmb["R"][2]])), exclude=_exclude)])
    icv = float(np.median(icvs)); icv_spread = float((np.percentile(icvs, 75) - np.percentile(icvs, 25)) / icv)
    norm = json.load(open(NORM_PATH))
    rules = json.load(open(QC_PATH)) if os.path.exists(QC_PATH) else {"spread_mm": 15, "shift_mm": 8, "largest_frac": 0.9, "model_agreement": 0.85, "icv_spread": 0.15}
    L, R = res["L"]["vol_mm3"], res["R"]["vol_mm3"]; asym = 100 * (L - R) / ((L + R) / 2)
    sexM = None if sex is None else int(str(sex).upper().startswith("M"))
    nrm = {"reference": f"OASIS-1 정상 {norm['age_range'][0]}~{norm['age_range'][1]}세, n={norm['n_cn']}", "z": None}
    if age is not None and sexM is not None:
        z, pct, pred = normative(L + R, age, sexM, icv, norm["total"])
        zl, pl, _ = normative(L, age, sexM, icv, norm["L"]); zr, pr, _ = normative(R, age, sexM, icv, norm["R"])
        nrm.update(z=z, percentile=pct, expected_mm3=pred, z_left=zl, percentile_left=pl, z_right=zr, percentile_right=pr,
                   age_in_range=bool(norm["age_range"][0] <= age <= norm["age_range"][1]))
        if not nrm["age_in_range"]: info["warnings"].append(f"나이 {age}세는 기준표 범위({norm['age_range'][0]}~{norm['age_range'][1]}세) 밖, 백분위는 참고만")
    a = norm["asym_cn"]; asym_flag = not (a["p2.5"] <= asym <= a["p97.5"])
    flags = qc_flags(res, icv_spread, info, rules)
    rep = {"module": "A_hippocampus", "version": "0.1",
           "input": {k: info[k] for k in ("source", "format", "orig_shape", "orig_zooms", "orig_axes")} | {"resampled": info.get("resampled", False)},
           "subject": {"age": age, "sex": sex},
           "hippocampus": {"left_mm3": L, "right_mm3": R, "total_mm3": L + R,
                           "left_head_mm3": res["L"]["head_mm3"], "left_body_tail_mm3": res["L"]["body_mm3"],
                           "right_head_mm3": res["R"]["head_mm3"], "right_body_tail_mm3": res["R"]["body_mm3"],
                           "asymmetry_pct": round(asym, 1), "asymmetry_unusual": bool(asym_flag)},
           "icv": {"cm3": round(icv, 1), "method": "아틀라스 9명 확대 배율의 중앙값", "spread_pct": round(100 * icv_spread, 1)},
           "normative": nrm, "interpretation": interpret(nrm["z"]),
           "qc": {"ok": len(flags) == 0, "flags": flags, "metrics": res}, "runtime_s": None}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if make_figure:
            figure(I, M, res, rep, os.path.join(out_dir, "overlay.png"), norm, age, sexM, icv); rep["figure"] = "overlay.png"
    rep["runtime_s"] = round(time.time() - t0, 1)
    if out_dir: json.dump(rep, open(os.path.join(out_dir, "report.json"), "w"), ensure_ascii=False, indent=1)
    return (rep, M) if return_mask else rep

if __name__ == "__main__":
    r = analyze(sys.argv[1], age=float(sys.argv[2]) if len(sys.argv) > 2 else None, sex=sys.argv[3] if len(sys.argv) > 3 else None,
                out_dir=sys.argv[4] if len(sys.argv) > 4 else None)
    print(json.dumps({k: r[k] for k in ("hippocampus", "icv", "normative", "interpretation", "runtime_s")}, ensure_ascii=False, indent=1))
    print("경고:", r["qc"]["flags"] or "없음")
