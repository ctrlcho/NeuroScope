import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from wmh import cache
recs = [json.load(open(f)) for f in sorted(glob.glob(cache.path("synth") + "/*.json"))]
print(f"대조군 {len(recs)}명, 합성 병변 {recs[0]['n_lesions']}개/명, "
      f"정답 부피 평균 {np.mean([r['gt_volume_ml'] for r in recs]):.2f} mL\n")
grows = [d["grow_t"] for d in recs[0]["sweep"]]
D = np.array([[d["dice"] for d in r["sweep"]] for r in recs])
P = np.array([[d["precision"] for d in r["sweep"]] for r in recs])
R = np.array([[d["recall"] for d in r["sweep"]] for r in recs])
print("grow_t   Dice(평균±SD)      precision   recall")
for j, g in enumerate(grows):
    print("  %.1f    %.3f ± %.3f      %.3f       %.3f" % (g, D[:, j].mean(), D[:, j].std(), P[:, j].mean(), R[:, j].mean()))
j = int(np.argmax(D.mean(0)))
print(f"\n=> 평균 Dice 최대: grow_t={grows[j]}  Dice={D[:,j].mean():.3f} ± {D[:,j].std():.3f}")
print("\n도메인 시프트 (작동점 grow_t=%s):" % recs[0]["shift"][0].get("grow_t", "cfg"))
names = [s["name"] for s in recs[0]["shift"]]
print("%-20s %-22s %-22s" % ("조건", "앵커 정규화 Dice", "고정 절대임계 Dice"))
for i, nm_ in enumerate(names):
    a = np.array([r["shift"][i]["normalized"]["dice"] for r in recs])
    b = np.array([r["shift"][i]["absolute"]["dice"] for r in recs])
    print("%-20s %.3f ± %.3f          %.3f ± %.3f" % (nm_, a.mean(), a.std(), b.mean(), b.std()))
