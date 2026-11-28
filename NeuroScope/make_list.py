import argparse
import csv
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "module-b"))
from wmh.io_oasis3 import list_sessions

SCANS = "OASIS3_data_files/scans"
DEMO = "demo-demographics/resources/csv/files/OASIS3_demographics.csv"
CDR = "UDSb4-Form_B4__Global_Staging__CDR__Standard_and_Supplemental/resources/csv/files/OASIS3_UDSb4_cdr.csv"
MRJ = "MRI-json-MRI_json_information/resources/csv/files/OASIS3_MR_json.csv"


def main():
    ap = argparse.ArgumentParser(description="OASIS-3 BIDS 폴더 → neuroscope batch 목록 CSV")
    ap.add_argument("--bids", required=True)
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--out", default="list.csv")
    ap.add_argument("--all-sessions", action="store_true")
    a = ap.parse_args()

    c = os.path.join(a.clinical, SCANS)
    demo = pd.read_csv(os.path.join(c, DEMO)).set_index("OASISID")
    cdr = pd.read_csv(os.path.join(c, CDR))
    mrj = pd.read_csv(os.path.join(c, MRJ), low_memory=False)
    mrj["base"] = mrj["filename"].astype(str).str.replace(r"\.json$", "", regex=True)
    model = mrj.drop_duplicates("base").set_index("base")["ManufacturersModelName"]

    sessions = sorted(list_sessions(a.bids), key=lambda s: (s.subject, s.days))
    if not a.all_sessions:
        seen = set()
        sessions = [s for s in sessions if not (s.subject in seen or seen.add(s.subject))]

    rows = []
    for s in sessions:
        if s.subject not in demo.index:
            continue
        d = demo.loc[s.subject]
        v = cdr[cdr.OASISID == s.subject].assign(gap=lambda x: (x.days_to_visit - s.days).abs()).sort_values("gap")
        base = os.path.basename(s.flair).replace(".nii.gz", "")
        scanner = s.flair_json.get("ManufacturersModelName") or model.get(base)
        rows.append({
            "id": s.label, "t1": s.t1, "flair": s.flair,
            "age": round(float(d.AgeatEntry) + s.days / 365.25, 2), "sex": "M" if d.GENDER == 1 else "F",
            "scanner": str(scanner).replace(" ", "_") if isinstance(scanner, str) else "",
            "cdr": v.CDRTOT.iloc[0] if len(v) else "", "cdr_gap_days": int(v.gap.iloc[0]) if len(v) else "",
            "subject": s.subject, "session": s.label, "days": s.days,
        })
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)}명 → {a.out} (장비 모름 {sum(not r['scanner'] for r in rows)}, CDR 없음 {sum(r['cdr'] == '' for r in rows)})")


if __name__ == "__main__":
    main()
