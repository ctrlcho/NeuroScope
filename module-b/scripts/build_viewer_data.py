"""웹 뷰어용 데이터 생성.

피험자별로 축상면 9장을 3x3 스프라이트 PNG 한 장에 담는다. 채널 사용:
  R = T1 그레이스케일
  G = '이 복셀이 살아남는 가장 엄격한 임계값의 인덱스' (0 = 병변 아님)
  B = 백질 영역 마스크 (255/0)
브라우저에서 임계값 슬라이더를 움직이면 G >= 선택인덱스 인 픽셀만 칠하면 되므로,
임계값별 마스크를 따로 저장하지 않고도 실제 3D 파이프라인 결과를 그대로 보여준다.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
from _load_cache import cached_subjects, load
from wmh.io_oasis import load_subject
from wmh.segment import hysteresis_grow, cleanup
from wmh.metrics import lesion_metrics, grade_from_load
from wmh.config import Config

from wmh.paths import data_root
ROOT = data_root()
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{W}/out/viewer"
os.makedirs(OUT, exist_ok=True)

GROWS = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
SHOW = ["OAS1_0025_MR1", "OAS1_0034_MR1", "OAS1_0013_MR1",
        "OAS1_0010_MR1", "OAS1_0021_MR1", "OAS1_0031_MR1"]
ZS = list(range(76, 125, 6))            # 9장
COLS, ROWS = 3, 3
cfg = Config.for_modality("t1")


def masks_for(dev, terr, vox):
    out = []
    for g in GROWS:
        m = cleanup(hysteresis_grow(dev, terr, g + 1.5, g), vox, cfg.min_lesion_mm3)
        out.append(m)
    return out


def main():
    data = {"grows": GROWS, "zs": ZS, "cols": COLS, "rows": ROWS,
            "subjects": [], "cohort": [], "config": cfg.as_dict()}

    # --- 코호트 전체: 임계값별 병변부하 (산점도용) ---
    for sid in cached_subjects():
        terr, dev, dvent, vox, meta = load(sid)
        loads, vols = [], []
        for m in masks_for(dev, terr, vox):
            loads.append(round(100.0 * m.sum() / terr.sum(), 3))
            vols.append(round(float(m.sum()) * float(np.prod(vox)) / 1000.0, 3))
        data["cohort"].append({
            "sid": sid, "age": meta["age"],
            "cdr": None if np.isnan(meta["cdr"]) else meta["cdr"],
            "mmse": None if np.isnan(meta["mmse"]) else meta["mmse"],
            "nwbv": meta["nwbv"], "sex": meta["sex"],
            "loads": loads, "vols": vols,
            "territory_ml": round(float(terr.sum()) * float(np.prod(vox)) / 1000.0, 2),
        })
        print("cohort", sid, flush=True)

    # --- 뷰어 대상 피험자: 스프라이트 + 임계값별 상세 지표 ---
    for sid in SHOW:
        terr, dev, dvent, vox, meta = load(sid)
        s = load_subject(ROOT, sid)
        ms = masks_for(dev, terr, vox)
        level = np.zeros(terr.shape, dtype=np.uint8)
        for k, m in enumerate(ms, start=1):
            level[m] = k                       # 더 엄격한 임계까지 살아남으면 큰 값
        stats = []
        for k, m in enumerate(ms):
            st = lesion_metrics(m, dvent, terr, vox, cfg.periventricular_mm)
            st["grade"] = grade_from_load(st["lesion_load_pct"], cfg.grade_cuts_pct)
            stats.append({k2: (round(v, 3) if isinstance(v, float) else v)
                          for k2, v in st.items() if k2 != "sid"})

        h, w = np.rot90(s.t1[:, :, ZS[0]]).shape
        sheet = np.zeros((ROWS * h, COLS * w, 3), dtype=np.uint8)
        for i, z in enumerate(ZS):
            r, c = divmod(i, COLS)
            base = np.clip(np.rot90(s.t1[:, :, z]) / 1700.0, 0, 1) * 255
            tile = np.zeros((h, w, 3), dtype=np.uint8)
            tile[..., 0] = base.astype(np.uint8)
            tile[..., 1] = np.rot90(level[:, :, z])
            tile[..., 2] = (np.rot90(terr[:, :, z]) * 255).astype(np.uint8)
            sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
        Image.fromarray(sheet).save(f"{OUT}/{sid}.png", optimize=True)

        data["subjects"].append({
            "sid": sid, "age": meta["age"],
            "cdr": None if np.isnan(meta["cdr"]) else meta["cdr"],
            "mmse": None if np.isnan(meta["mmse"]) else meta["mmse"],
            "nwbv": meta["nwbv"], "sex": meta["sex"],
            "tile_w": int(w), "tile_h": int(h), "stats": stats,
            "sprite": f"{sid}.png",
        })
        print("viewer", sid, flush=True)

    with open(f"{OUT}/data.json", "w") as fh:
        json.dump(data, fh, ensure_ascii=False)
    print("-> out/viewer/data.json")


if __name__ == "__main__":
    main()
