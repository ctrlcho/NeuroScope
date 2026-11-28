"""병변 마스크를 3D NIfTI(.nii.gz)로 내보낸다.

파이프라인은 처음부터 3D 볼륨으로 계산하지만 지금까지는 표와 그림만 저장했다.
다른 모듈(통합 리포트, 모듈 A/C)과 붙이거나 3D Slicer, FSLeyes, ITK-SNAP 에서
직접 열어보려면 볼륨 파일이 필요하므로 이 스크립트로 내보낸다.

좌표계는 입력 T1(T88_111)의 affine 을 그대로 물려주므로, 원본 T1 위에 올리면
바로 정렬된다. 39명 전원이 같은 아틀라스 공간이라 서로 겹쳐 볼 수도 있다.

사용법
  python3 scripts/export_nifti.py                 # 39명 전원, 마스크만
  python3 scripts/export_nifti.py --subject OAS1_0031_MR1
  python3 scripts/export_nifti.py --with-score    # 편차 점수 맵까지 (용량 큼)
  python3 scripts/export_nifti.py --with-t1       # T1 원본도 nii.gz 로 변환

내보내는 파일 (피험자당)
  <sid>_lesion.nii.gz        병변 마스크           uint8  0/1
  <sid>_wm_territory.nii.gz  평가에 쓴 백질 영역    uint8  0/1
  <sid>_labels.nii.gz        1=백질영역, 2=병변     uint8  뷰어에서 한 번에 보기 편함
  <sid>_devscore.nii.gz      정상 기준 대비 편차(σ) float32  (--with-score)
  <sid>_t1.nii.gz            입력 T1               int16    (--with-t1)
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import nibabel as nib

from _load_cache import cached_subjects, load
from wmh.io_oasis import load_subject, _one
from wmh.paths import data_root
from wmh.config import Config
from wmh.segment import hysteresis_grow, cleanup
from wmh.metrics import lesion_metrics, grade_from_load

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, "out", "nifti")


def t1_reference(root, sid):
    """입력 T1 의 affine 과 헤더 zoom (좌표계를 그대로 물려주기 위해)."""
    hdr = _one(os.path.join(root, sid, "PROCESSED", "MPRAGE", "T88_111",
                            f"{sid}_mpr_n*_anon_111_t88_masked_gfc.hdr"))
    img = nib.load(hdr)
    return img.affine, tuple(float(z) for z in img.header.get_zooms()[:3]), hdr


def save(arr, affine, zooms, path, dtype):
    img = nib.Nifti1Image(np.asarray(arr, dtype=dtype), affine)
    img.header.set_zooms(zooms)
    img.header.set_xyzt_units("mm")
    nib.save(img, path)
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser(description="병변 마스크 NIfTI 내보내기")
    ap.add_argument("--subject", help="한 명만 (기본: 캐시된 전원)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--with-score", action="store_true", help="편차 점수 맵도 저장")
    ap.add_argument("--with-t1", action="store_true", help="입력 T1 도 nii.gz 로 변환")
    a = ap.parse_args()

    root = data_root(a.root)
    cfg = Config.for_modality("t1")
    os.makedirs(a.outdir, exist_ok=True)
    sids = [a.subject] if a.subject else cached_subjects()
    if not sids:
        raise SystemExit("전처리 캐시가 없습니다. 먼저 python3 scripts/prep_cache.py 40 을 돌리세요.")

    index, total_bytes = [], 0
    print(f"{len(sids)}명 -> {a.outdir}")
    for sid in sids:
        t = time.time()
        terr, dev, dvent, vox, meta = load(sid)
        mask = cleanup(hysteresis_grow(dev, terr, cfg.seed_t, cfg.grow_t),
                       vox, cfg.min_lesion_mm3)
        affine, zooms, t1_hdr = t1_reference(root, sid)

        d = os.path.join(a.outdir, sid)
        os.makedirs(d, exist_ok=True)
        written = {}
        written["lesion"] = save(mask, affine, zooms, f"{d}/{sid}_lesion.nii.gz", np.uint8)
        written["wm_territory"] = save(terr, affine, zooms,
                                       f"{d}/{sid}_wm_territory.nii.gz", np.uint8)
        labels = terr.astype(np.uint8)          # 1 = 백질 영역
        labels[mask] = 2                        # 2 = 병변
        written["labels"] = save(labels, affine, zooms, f"{d}/{sid}_labels.nii.gz", np.uint8)
        if a.with_score:
            written["devscore"] = save(np.where(terr, dev, 0.0), affine, zooms,
                                       f"{d}/{sid}_devscore.nii.gz", np.float32)
        if a.with_t1:
            t1 = np.squeeze(np.asarray(nib.load(t1_hdr).dataobj))
            written["t1"] = save(t1, affine, zooms, f"{d}/{sid}_t1.nii.gz", np.int16)

        st = lesion_metrics(mask, dvent, terr, vox, cfg.periventricular_mm)
        st["grade"] = grade_from_load(st["lesion_load_pct"], cfg.grade_cuts_pct)
        index.append({
            "sid": sid, "age": meta["age"], "sex": meta["sex"],
            "cdr": None if np.isnan(meta["cdr"]) else meta["cdr"],
            "shape": list(mask.shape), "voxel_mm": list(vox),
            "files": {k: os.path.basename(
                f"{sid}_{'wm_territory' if k == 'wm_territory' else k}.nii.gz")
                for k in written},
            "metrics": {k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in st.items() if k != "sid"},
        })
        total_bytes += sum(written.values())
        print(f"  {sid}  병변 {st['lesion_volume_ml']:6.2f} mL / 부하 {st['lesion_load_pct']:5.2f}%"
              f"   {sum(written.values())/1e3:7.0f} KB   [{time.time()-t:.1f}s]", flush=True)

    meta_path = os.path.join(a.outdir, "index.json")
    with open(meta_path, "w") as fh:
        json.dump({
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "space": "OASIS Talairach-88 (T88_111), 176x208x176, 1mm isotropic",
            "note": "모든 피험자가 같은 아틀라스 공간이므로 서로 겹쳐 볼 수 있습니다.",
            "label_values": {"0": "배경", "1": "평가에 쓴 백질 영역", "2": "병변"},
            "config": cfg.as_dict(),
            "subjects": index,
        }, fh, ensure_ascii=False, indent=1)

    with open(os.path.join(a.outdir, "README.txt"), "w") as fh:
        fh.write(f"""모듈 B: 백질 신호 이상 분할 결과 (3D NIfTI)
생성 {time.strftime('%Y-%m-%d %H:%M')}, 피험자 {len(index)}명

공간
  OASIS Talairach-88 (T88_111), 176 x 208 x 176, 1 mm 등방
  affine 은 입력 T1 과 동일하므로 원본 T1 위에 그대로 올라갑니다.
  39명 전원이 같은 공간이라 피험자 간 겹쳐 보기도 됩니다.

파일 (피험자 폴더마다)
  *_lesion.nii.gz        병변 마스크            uint8, 0/1
  *_wm_territory.nii.gz  평가 대상 백질 영역     uint8, 0/1
  *_labels.nii.gz        1=백질영역 2=병변       uint8  (뷰어에서 한 번에 보기)
  *_devscore.nii.gz      정상 기준 대비 편차(σ)  float32 (--with-score 로 생성)
  *_t1.nii.gz            입력 T1                int16   (--with-t1 로 생성)

열어보기
  FSLeyes / ITK-SNAP / 3D Slicer 에서 T1 을 먼저 열고 *_lesion.nii.gz 를 오버레이
  python:  import nibabel as nib; m = nib.load('..._lesion.nii.gz').get_fdata()

주의
  이것은 T1 기반 대리 지표입니다. FLAIR 에서의 WMH 정답 분할이 아닙니다.
  임계값: seed {cfg.seed_t}σ / grow {cfg.grow_t}σ (합성 병변 정답 기준으로 선택)
  자세한 내용과 한계는 report/report.pdf 참고.

피험자별 수치는 index.json 과 out/results.csv 에 있습니다.
""")
    print(f"\n총 {total_bytes/1e6:.1f} MB")
    print(f"-> {a.outdir}/  (index.json, README.txt 포함)")


if __name__ == "__main__":
    main()
