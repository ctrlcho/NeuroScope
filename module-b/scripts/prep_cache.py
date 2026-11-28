"""피험자별 전처리 결과를 캐시한다 (재개 가능).

전처리(정합 공간 마스크, 거리변환, 정규화)는 피험자당 ~7초 걸리지만 임계값과 무관하다.
그래서 territory 안의 편차 점수만 뽑아 압축 저장해두고, 이후 임계값 실험, 배치, 
그림 그리기는 전부 이 캐시에서 돌린다. (피험자당 약 2 MB)

사용법:  python3 scripts/prep_cache.py [최대 처리 인원]
        이미 캐시된 피험자는 건너뛰므로 여러 번 나눠 실행해도 된다.
"""
import sys, os, time, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from _prep import setup, prep, ROOT
from wmh.io_oasis import list_subjects
from wmh import cache

OUT = cache.path("subj")
os.makedirs(OUT, exist_ok=True)


def cache_file(sid):
    return os.path.join(OUT, f"{sid}.npz")


def main(limit=5):
    cfg, pri, nm = setup()
    todo = [s for s in list_subjects(ROOT) if not os.path.exists(cache_file(s))]
    print(f"남은 인원 {len(todo)}명, 이번에 {min(limit, len(todo))}명 처리")
    for sid in todo[:limit]:
        t = time.time()
        s, terr, dev, dvent, raw, anchors = prep(sid, cfg, pri, nm)
        idx = np.flatnonzero(terr).astype(np.int32)
        np.savez_compressed(
            cache_file(sid),
            idx=idx,
            dev=dev.reshape(-1)[idx].astype(np.float16),
            raw=raw.reshape(-1)[idx].astype(np.float16),
            dvent=np.minimum(dvent.reshape(-1)[idx], 200).astype(np.float16),
            shape=np.array(terr.shape), voxel=np.array(s.voxel_mm),
            meta=np.array([str(s.meta)], dtype=object),
            age=np.array(s.meta["age"] if s.meta["age"] is not None else np.nan),
            cdr=np.array(s.meta["cdr"] if s.meta["cdr"] is not None else np.nan),
            mmse=np.array(s.meta["mmse"] if s.meta["mmse"] is not None else np.nan),
            nwbv=np.array(s.meta["nwbv"] if s.meta["nwbv"] is not None else np.nan),
            etiv=np.array(s.meta["etiv"] if s.meta["etiv"] is not None else np.nan),
            sex=np.array(str(s.meta["sex"])),
            is_control=np.array(sid in list(nm["sids"])),
            wm_peak=np.array(anchors["wm_peak"]), gm_peak=np.array(anchors["gm_peak"]),
        )
        del s, terr, dev, dvent, raw
        gc.collect()
        print(f"  {sid}  {time.time()-t:.1f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
