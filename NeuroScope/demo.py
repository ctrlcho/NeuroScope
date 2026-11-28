import argparse
import csv
import glob
import io
import json
import multiprocessing as mp
import os
import queue
import time

import gradio as gr
import numpy as np
from PIL import Image

from neuroscope import analyze_steps, status, summarize
from summary_figure import render, set_font

NAMES = {"A": "해마 (모듈 A)", "C": "뇌실 (모듈 C)", "B": "백질 병변 (모듈 B)"}
NEXT = {"A": "뇌실(모듈 C) 계산 중... 1~2분", "C": "백질 병변(모듈 B) 계산 중... 6~10분",
        "B": "결과지 만드는 중..."}
NOTICE = "연구용 시제품입니다. 진단 도구가 아니며, 이 화면은 이 컴퓨터에서만 열립니다."


def read_rows(paths):
    rows = {}
    for p in paths:
        with open(p, encoding="utf-8-sig") as f:
            rows.update({r["id"]: r for r in csv.DictReader(f)})
    return rows


def num(v):
    return float(v) if v not in (None, "") else None


def wmh_figure(flair, mask, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    img = nib.as_closest_canonical(nib.load(flair))
    f = img.get_fdata()
    m = np.asarray(nib.as_closest_canonical(nib.load(mask)).dataobj)
    per_slice = (m > 0).sum(axis=(0, 1))
    if per_slice.sum():
        cum = np.cumsum(per_slice) / per_slice.sum()
        zs = [int(np.searchsorted(cum, q)) for q in (0.2, 0.5, 0.8)]
    else:
        zs = [int(f.shape[2] * q) for q in (0.4, 0.5, 0.6)]
    zx, zy = img.header.get_zooms()[:2]
    set_font()
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), facecolor="black")
    vmax = np.percentile(f[f > 0], 99.5) if (f > 0).any() else 1
    for ax, z in zip(axes, zs):
        ax.imshow(np.rot90(f[:, :, z]), cmap="gray", vmin=0, vmax=vmax, aspect=zy / zx)
        lab = np.rot90(m[:, :, z]).astype(float)
        ax.imshow(np.ma.masked_where(lab == 0, lab), cmap=matplotlib.colors.ListedColormap(["#ff3b30", "#ffd60a"]),
                  vmin=1, vmax=2, alpha=0.8, aspect=zy / zx, interpolation="nearest")
        ax.axis("off")
    fig.suptitle("백질 병변 (빨강: 뇌실 주위, 노랑: 심부)", color="white", fontsize=12)
    fig.savefig(dest, dpi=110, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    return dest


def image(path):
    return path if path and os.path.exists(path) else None


def black_panels(path, picks, names, title):
    if not path:
        return None
    px = np.asarray(Image.open(path).convert("RGB"))
    h = px.shape[0]
    blank = [y for y in np.where((px > 245).all(axis=(1, 2)))[0] if y > h * 0.3]
    top = px[:blank[0]] if blank else px
    ink = (top < 245).any(axis=2)
    band = np.where(ink.mean(axis=1) > 0.4)[0]
    cols = np.where(ink[band].any(axis=0))[0]
    runs = [r for r in np.split(cols, np.where(np.diff(cols) > 1)[0] + 1) if len(r) > 50]
    if len(runs) <= max(picks):
        return Image.fromarray(px)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    crops = []
    for i in picks:
        crop = top[band[0] + 1:band[-1], runs[i][0] + 1:runs[i][-1]]
        lit = (crop > 15).any(axis=2)
        ys, xs = np.where(lit.any(axis=1))[0], np.where(lit.any(axis=0))[0]
        if len(ys) and len(xs):
            crop = crop[max(ys[0] - 4, 0):ys[-1] + 5, max(xs[0] - 4, 0):xs[-1] + 5]
        crops.append(crop)
    set_font()
    width = 4 * sum(c.shape[1] / c.shape[0] for c in crops) * 1.08
    fig, axes = plt.subplots(1, len(picks), figsize=(width, 4), facecolor="black")
    for ax, crop, name in zip(axes, crops, names):
        ax.imshow(crop)
        ax.set_title(name, color="white", fontsize=11)
        ax.axis("off")
    fig.suptitle(title, color="white", fontsize=12)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=110, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    return Image.open(buf)


def hippo_view(path):
    return black_panels(path, (1, 3), ("왼쪽", "오른쪽"), "해마 (빨간 선, 옆에서 본 단면)")


def ventricle_view(path):
    return black_panels(path, (0, 1), ("뇌만 추출한 T1", "뇌실 표시"), "뇌실 (빨강)")


def module_images(out_dir, c, flair):
    a_img = hippo_view(image(os.path.join(out_dir, "A", "overlay.png")))
    c_img = ventricle_view(image(os.path.join(out_dir, "C", c["files"]["overlay_png"]))) if c and c.get("files") else None
    b_img = os.path.join(out_dir, "B", "wmh_overlay.png")
    mask = os.path.join(out_dir, "B", "wmh_mask.nii.gz")
    if not os.path.exists(b_img) and flair and os.path.exists(flair) and os.path.exists(mask):
        wmh_figure(flair, mask, b_img)
    return a_img, c_img, image(b_img)


def stage_line(stage, out, secs):
    if out is None:
        return f"- **{NAMES[stage]}** {secs:.0f}초: 실패 또는 건너뜀"
    if stage == "A":
        vol, z, word, high = f"{out['hippocampus']['total_mm3']:,} mm³", out["normative"].get("z"), "위축 의심", False
    elif stage == "C":
        vol, z, word, high = f"{out['ventricle_volume_ml']:.1f} mL", out["normative"].get("z"), "큼", True
    else:
        vol, z, word, high = f"{out['wmh']['lesion_volume_ml']:.1f} mL", out["normative"].get("z"), "많음", True
    zt = f"z {z:+.2f} → {status(z, high, word)}" if z is not None else "정상 비교 불가"
    return f"- **{NAMES[stage]}** {secs:.0f}초: {vol}, {zt}"


def summary_md(res):
    s = res["summary"]
    lines = [f"**{s['headline']}**", ""] if s.get("headline") else []
    comp = s.get("composite")
    if comp:
        lines.append(f"- 종합 점수: **{comp['status']}** (z {comp['z']:+.2f}, 정상인 백분위 {comp['percentile']:.0f})")
    lines += [f"- {f}" for f in s["findings"]]
    lines += [f"- ⚠ {w}" for w in s["warnings"]]
    lines += [f"- 참고: {n}" for n in s.get("notes", [])]
    return "\n".join(lines)


def _child(q, args):
    try:
        for item in analyze_steps(*args):
            q.put(item)
    except BaseException as e:
        q.put(("error", f"{type(e).__name__}: {e}"))


def steps_in_child(*args):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(q, args))
    p.start()
    try:
        while True:
            try:
                stage, out = q.get(timeout=1)
            except queue.Empty:
                if not p.is_alive():
                    raise RuntimeError("분석 프로세스가 중간에 끝남")
                continue
            if stage == "error":
                raise RuntimeError(out)
            yield stage, out
            if stage == "done":
                return
    finally:
        p.join(timeout=5)


def run_live(case_id, rows, out_root, device):
    r = rows[case_id]
    out_dir = os.path.join(out_root, f"{case_id}_{time.strftime('%m%d_%H%M%S')}")
    head = [f"### {case_id}, {num(r.get('age')) or 0:.0f}세 {r.get('sex') or ''}", f"결과 폴더: `{out_dir}`", ""]
    log, imgs, sheet = [], [None, None, None], None
    t0 = last = time.time()
    yield "\n".join(head + ["- 해마(모듈 A) 계산 중... 2분쯤"]), *imgs, sheet
    for stage, out in steps_in_child(r["t1"], r.get("flair") or None, num(r.get("age")), r.get("sex") or None,
                                    case_id, out_dir, r.get("scanner") or None, device):
        now = time.time()
        if stage == "done":
            sheet = os.path.join(out_dir, "summary.png")
            render(out, sheet)
            log += ["", f"**완료 {now - t0:.0f}초**", "", summary_md(out)]
            yield "\n".join(head + log), *imgs, sheet
            return
        log.append(stage_line(stage, out, now - last))
        last = now
        if stage == "A":
            imgs[0] = hippo_view(image(os.path.join(out_dir, "A", "overlay.png")))
        elif stage == "C":
            imgs[1] = module_images(out_dir, out, None)[1]
        else:
            imgs[2] = module_images(out_dir, None, r.get("flair"))[2]
        yield "\n".join(head + log + [f"- {NEXT[stage]}"]), *imgs, sheet


def saved_items(roots):
    items = {}
    for root in roots:
        for p in glob.glob(os.path.join(root, "*", "result.json")):
            items[os.path.basename(os.path.dirname(p))] = os.path.abspath(os.path.dirname(p))
    return items


def show_saved(name, items, rows):
    if not name or name not in items:
        return "", None, None, None, None
    d = items[name]
    with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
        res = json.load(f)
    res["summary"] = summarize(res["A_hippocampus"], res["B_wmh"], res["C_ventricle"], res["errors"],
                               res["subject"]["scanner"])
    sheet = os.path.join(d, "summary.png")
    render(res, sheet)
    flair = (res.get("input") or {}).get("flair") or rows.get(res["subject"]["id"], {}).get("flair")
    head = f"### {name}\n결과 폴더: `{d}`, 처리 시간 {res.get('runtime_s', 0):.0f}초\n\n"
    return head + summary_md(res), *module_images(d, res.get("C_ventricle"), flair), sheet


def main():
    ap = argparse.ArgumentParser(description="NeuroScope 데모 화면 (이 컴퓨터에서만 열림)")
    ap.add_argument("--cases", required=True, help="실행 탭에 보일 영상 목록 CSV (id,t1,flair,age,sex[,scanner])")
    ap.add_argument("--list", nargs="*", default=[], help="저장된 결과의 FLAIR 경로를 찾을 목록 CSV")
    ap.add_argument("--out", required=True, help="실행 결과를 저장할 폴더")
    ap.add_argument("--saved", nargs="*", default=[], help="저장된 결과를 찾을 폴더 (--out은 자동 포함)")
    ap.add_argument("--featured", nargs="*", default=[], help="저장된 결과 목록 맨 위에 둘 이름")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    cases = read_rows([a.cases])
    rows = {**read_rows(a.list), **cases}
    roots = [a.out] + a.saved

    def choices():
        items = saved_items(roots)
        live = sorted((k for k in items if k not in a.featured and os.path.dirname(items[k]) == os.path.abspath(a.out)),
                      reverse=True)
        rest = sorted(k for k in items if k not in a.featured and k not in live)
        return items, [k for k in a.featured if k in items] + live + rest

    def go(case_id):
        yield from run_live(case_id, rows, a.out, a.device)

    def pick(name):
        return show_saved(name, choices()[0], rows)

    def refresh():
        return gr.Dropdown(choices=choices()[1])

    with gr.Blocks(title="NeuroScope") as app:
        gr.Markdown(f"# NeuroScope: 뇌 MRI 다중 지표\n{NOTICE}")
        with gr.Tab("실행"):
            with gr.Row():
                case = gr.Dropdown(list(cases), value=next(iter(cases), None), label="영상", scale=3)
                run = gr.Button("실행", variant="primary", scale=1)
            log = gr.Markdown()
            with gr.Row():
                ia, ic, ib = (gr.Image(label=n, type="filepath") for n in ("해마 (A)", "뇌실 (C)", "백질 병변 (B)"))
            sheet = gr.Image(label="결과지", type="filepath")
            run.click(go, case, [log, ia, ic, ib, sheet])
        with gr.Tab("저장된 결과"):
            with gr.Row():
                saved = gr.Dropdown(choices()[1], label="결과 (이름을 쳐서 찾기)", filterable=True, scale=3)
                again = gr.Button("목록 새로고침", scale=1)
            slog = gr.Markdown()
            with gr.Row():
                sa, sc, sb = (gr.Image(label=n, type="filepath") for n in ("해마 (A)", "뇌실 (C)", "백질 병변 (B)"))
            ssheet = gr.Image(label="결과지", type="filepath")
            saved.change(pick, saved, [slog, sa, sc, sb, ssheet])
            again.click(refresh, None, saved)
    app.queue().launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=True,
                       allowed_paths=[os.path.abspath(p) for p in roots])


if __name__ == "__main__":
    main()
