#!/usr/bin/env python3
"""OASIS-3 전처리: 뇌 마스크 + 조직분할을 만들어 FLAIR 격자로 옮기고 캐시한다.

WMH 챌린지 전처리(prep_wmh.py)와 같은 고전적 경로(딥러닝 없음)에
**T1 -> FLAIR 강체 정합** 한 단계가 추가된다.

  T1 (1 mm, 원공간)
    1. MNI152 -> T1  SyNRA 정합, 템플릿 뇌 마스크를 워프       -> 뇌 마스크
    2. N4 바이어스 보정
    3. Atropos 3클래스(+MRF) / 히스토그램 GMM                -> CSF, GM, WM
  T1 -> FLAIR  강체 정합 (같은 세션의 같은 머리이므로 6자유도면 충분)
    4. 뇌 마스크, 조직분할을 FLAIR 격자로 (라벨 보간)
    5. FLAIR N4 바이어스 보정 (챌린지의 'pre' 단계에 해당)

이어받기 됩니다. 다시 실행하면 안 된 세션만 처리합니다.
  python3 scripts/prep_oasis3.py            # 전부
  python3 scripts/prep_oasis3.py 3          # 3세션만
  python3 scripts/prep_oasis3.py --stats    # 진행 상황
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmh import io_oasis3 as io                      # noqa: E402
from wmh.prep import prepare                          # noqa: E402

CACHE = os.path.join(os.environ.get("MODULEB_CACHE", os.path.expanduser("~/mb_cache")), "oasis3")


def process(sf):
    r = prepare(sf.t1, sf.flair)
    r.pop("ventricles")
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(io.cache_key(CACHE, sf.label), **r)
    return r


def main():
    sess = io.list_sessions()
    todo = [s for s in sess if not os.path.exists(io.cache_key(CACHE, s.label))]
    if "--stats" in sys.argv:
        print(f"완료 {len(sess) - len(todo)}/{len(sess)}")
        for s in sess:
            k = io.cache_key(CACHE, s.label)
            if os.path.exists(k):
                z = np.load(k)
                print(f"  {s.label:20s} 뇌 {float(z['brain_ml']):5.0f} mL  WM atropos "
                      f"{float(z['a_wm']):4.0f} / gmm {float(z['g_wm']):4.0f}  MI {float(z['reg_mi']):.3f}"
                      f"  {float(z['secs']):5.0f}s")
        return
    if not todo:
        print(f"이미 전부 완료: {len(sess)}세션")
        return
    for a in sys.argv[1:]:
        if a.isdigit():
            todo = todo[:int(a)]
    print(f"전체 {len(sess)}세션 중 이번에 {len(todo)}세션 처리", flush=True)
    for i, s in enumerate(todo, 1):
        try:
            m = process(s)
        except Exception as e:                       # 한 세션이 실패해도 계속
            print(f"  [{i}/{len(todo)}] {s.label} 실패: {e}", flush=True)
            continue
        print(f"  [{i}/{len(todo)}] {s.label:20s} 뇌 {m['brain_ml']:5.0f} mL  WM atropos "
              f"{m['a_wm']:4.0f} / gmm {m['g_wm']:4.0f}  MI {m['reg_mi']:.3f}  {m['secs']:4.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
