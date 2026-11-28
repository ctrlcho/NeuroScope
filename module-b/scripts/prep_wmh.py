#!/usr/bin/env python3
"""WMH 챌린지 전처리: 뇌 마스크 + 조직분할을 피험자별로 만들어 캐시한다.

왜 필요한가
-----------
OASIS-1 은 두개골 제거된 T1 과 FSL FAST 조직분할이 같이 배포된다.
WMH 챌린지는 원본에 가까운 영상만 준다(`3DT1_mask` 는 뇌 마스크가 아니라 촬영범위 마스크다).
그래서 이 두 가지를 직접 만들어야 한다.

방법 (ANTs, 고전적 경로, 딥러닝 없음)
  1. 뇌 마스크: MNI152 템플릿을 피험자 T1 에 정합(SyNRA)하고 템플릿의 뇌 마스크를 워프
  2. 조직분할: 그 마스크 안에서 T1 에 Atropos(3클래스, MRF) -> CSF / GM / WM

이어받기 됩니다. 한 번에 다 못 돌려도 다시 실행하면 안 된 사람만 처리합니다.
  python3 scripts/prep_wmh.py           # 전부 (오래 걸림)
  python3 scripts/prep_wmh.py 6         # 6명만
  python3 scripts/prep_wmh.py --stats   # 진행 상황과 부피 요약만
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import io_wmh as io                                  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL_DIR = os.path.join(HERE, "templates")
TPL = os.path.join(TPL_DIR, "MNI152_T1_1mm.nii.gz")
TPL_MASK = os.path.join(TPL_DIR, "MNI152_T1_1mm_Brain_Mask.nii.gz")
CACHE = os.environ.get("MODULEB_CACHE", os.path.expanduser("~/mb_cache"))
OUT = os.path.join(CACHE, "wmh")
DATA = os.environ.get("WMH_ROOT", os.path.expanduser("~/0_repos/ku/wmh_challenge"))


def data_root():
    for c in (DATA,
              os.path.join(os.path.dirname(HERE), "wmh_challenge")):
        if os.path.isdir(os.path.join(c, "training")):
            return c
    raise SystemExit("WMH 데이터를 찾지 못했습니다. WMH_ROOT 환경변수로 알려주세요.\n"
                     "  python3 scripts/download_wmh.py training 로 먼저 받으세요.")


def need_templates():
    if os.path.exists(TPL) and os.path.exists(TPL_MASK):
        return
    raise SystemExit(
        f"MNI 템플릿이 없습니다: {TPL_DIR}\n"
        "  python3 scripts/fetch_template.py 로 받으세요 (11 MB).")


def key(rel: str) -> str:
    return os.path.join(OUT, rel.replace("/", "__") + ".npz")


def process(d: str, rel: str, ants, tpl, tmask):
    t0 = time.time()
    t1 = ants.image_read(os.path.join(d, "pre", "T1.nii.gz"))

    # 1) 뇌 마스크 = 템플릿 뇌 마스크를 피험자 T1 로 워프 (SyNRA)
    reg = ants.registration(fixed=t1, moving=tpl, type_of_transform="SyNRA",
                            aff_metric="mattes", verbose=False)
    bm = ants.apply_transforms(fixed=t1, moving=tmask,
                               transformlist=reg["fwdtransforms"],
                               interpolator="nearestNeighbor")
    brain = bm.numpy() > 0.5
    bimg = ants.from_numpy(brain.astype("float32"), origin=t1.origin,
                           spacing=t1.spacing, direction=t1.direction)

    # 2) N4 바이어스장 보정 (슬라이스가 두꺼워 코일 감도 편차가 크다)
    t1n = ants.n4_bias_field_correction(t1, mask=bimg)

    # 3) 조직분할을 두 방식으로 저장해 두고 나중에 Dice 로 고른다.
    #    - atropos : ANTs Atropos(3클래스 + MRF). 대비가 나쁜 피험자에서
    #                k-means 초기화가 무너져 WM 이 거의 0 이 되는 사례가 있다.
    #    - gmm     : 우리 히스토그램 1D 3성분 GMM. 파국적 실패는 없지만
    #                3mm 슬라이스의 부분용적 때문에 WM 을 과소추정하는 경향이 있다.
    a = ants.atropos(a=t1n, x=bimg, i="kmeans[3]", m="[0.2,1x1x1]", c="[5,0]")
    seg_atropos = a["segmentation"].numpy().astype(np.uint8)
    seg_atropos[~brain] = 0
    seg_gmm = io.gmm3_labels(t1n.numpy(), brain)

    vox = float(np.prod(t1.spacing))
    ml = lambda m: float(m.sum() * vox / 1000.0)   # noqa: E731
    meta = dict(rel=rel, brain_ml=ml(brain),
                a_csf=ml(seg_atropos == 1), a_gm=ml(seg_atropos == 2), a_wm=ml(seg_atropos == 3),
                g_csf=ml(seg_gmm == 1), g_gm=ml(seg_gmm == 2), g_wm=ml(seg_gmm == 3),
                zooms=np.array(t1.spacing, float), secs=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(key(rel), brain=brain, seg_atropos=seg_atropos, seg_gmm=seg_gmm,
                        **{k: v for k, v in meta.items() if k != "rel"})
    return meta


def main():
    root = data_root()
    subs = io.list_subjects(root)
    todo = [(s, sc, sid, d) for s, sc, sid, d in subs
            if not os.path.exists(key("/".join(x for x in (s, sc, sid) if x)))]

    if "--stats" in sys.argv:
        done = len(subs) - len(todo)
        print(f"완료 {done}/{len(subs)}")
        if done:
            rows = []
            for s, sc, sid, d in subs:
                k = key("/".join(x for x in (s, sc, sid) if x))
                if os.path.exists(k):
                    z = np.load(k)
                    rows.append((s, float(z["brain_ml"]),
                                 float(z["a_wm"]), float(z["g_wm"])))
            import collections
            by = collections.defaultdict(list)
            for r in rows:
                by[r[0]].append(r[1:])
            print(f"{'site':12s}{'뇌 mL':>9s}{'WM(atropos)':>13s}{'WM(gmm)':>10s}")
            for s in sorted(by):
                m = np.array(by[s])
                print(f"{s:12s}" + "".join(f"{m[:, i].mean():10.0f}" for i in range(3)))
        return

    if not todo:
        print(f"이미 전부 완료: {len(subs)}명")
        return
    need_templates()

    limit = None
    for a in sys.argv[1:]:
        if a.isdigit():
            limit = int(a)
    if limit:
        todo = todo[:limit]

    import ants
    tpl = ants.image_read(TPL)
    tmask = ants.image_read(TPL_MASK)
    print(f"남은 {len(subs) - (len(subs) - len(todo))}... 이번에 {len(todo)}명 처리", flush=True)
    for i, (s, sc, sid, d) in enumerate(todo, 1):
        rel = "/".join(x for x in (s, sc, sid) if x)
        m = process(d, rel, ants, tpl, tmask)
        print(f"  [{i}/{len(todo)}] {rel:22s} 뇌 {m['brain_ml']:5.0f} mL  "
              f"WM atropos {m['a_wm']:5.0f} / gmm {m['g_wm']:5.0f}  {m['secs']:4.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
