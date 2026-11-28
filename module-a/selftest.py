"""설치 확인: OASIS-1 OAS1_0001(disc1)로 한 번 돌려서 결과가 그럴듯한지 확인 (CPU 약 3분)

    python selftest.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from hippo import analyze, config
from hippo.hippo_report import is_trio

assert is_trio("TrioTim") and is_trio("TRIO TIM") and not is_trio(None) and not is_trio("Biograph_mMR"), "장비 이름 판별이 이상함"

SID = "OAS1_0001_MR1"
p = config.OASIS1_TABLE
row = (pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)).set_index("ID").loc[SID]
r = analyze(os.path.join(config.fs_dir(SID), "orig.mgz"), float(row["Age"]), row["M/F"], out_dir="selftest_out")
h, icv = r["hippocampus"], r["icv"]["cm3"]
assert 2000 < h["left_mm3"] < 5000 and 2000 < h["right_mm3"] < 5000, f"해마 부피가 이상함: {h}"
assert abs(icv / row["eTIV"] - 1) < 0.1, f"두개내 부피가 OASIS eTIV와 10% 넘게 다름: {icv} vs {row['eTIV']}"
assert r["normative"]["z"] is not None and os.path.exists("selftest_out/overlay.png")
print(f"설치 확인 통과 ({r['runtime_s']}초), 결과는 selftest_out/report.json, overlay.png")
