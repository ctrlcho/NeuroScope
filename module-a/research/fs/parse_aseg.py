"""FreeSurfer aseg.stats → 피험자별 해마, 편도, 측두각, 뇌실 부피와 ICV 표"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, re, sys, pandas as pd, numpy as np
ROOT = sys.argv[1] if len(sys.argv) > 1 else RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"
KEEP = {"Left-Hippocampus": "hip_L", "Right-Hippocampus": "hip_R", "Left-Amygdala": "amy_L", "Right-Amygdala": "amy_R",
        "Left-Inf-Lat-Vent": "ilv_L", "Right-Inf-Lat-Vent": "ilv_R", "Left-Lateral-Ventricle": "lv_L", "Right-Lateral-Ventricle": "lv_R"}
rows = []
for f in sorted(glob.glob(f"{ROOT}/disc*/OAS1_*/stats/aseg.stats")):
    txt = open(f).read()
    r = {"ID": re.search(r"subjectname (\S+)", txt).group(1)}
    m = re.search(r"IntraCranialVol, ICV, Intracranial Volume, ([\d.]+)", txt); r["fs_icv"] = float(m.group(1)) if m else np.nan
    m = re.search(r"BrainSegVol, Brain Segmentation Volume, +([\d.]+)", txt); r["fs_brainseg"] = float(m.group(1)) if m else np.nan
    for line in txt.splitlines():
        if line.startswith("#"): continue
        p = line.split()
        if len(p) >= 5 and p[4] in KEEP: r[KEEP[p[4]]] = float(p[3])
    r["disc"] = re.search(r"/(disc\d+)/", f).group(1)
    rows.append(r)
df = pd.DataFrame(rows)
df["hip"] = df.hip_L + df.hip_R
df.to_csv("fs_aseg_volumes.csv", index=False)
print(len(df), "subjects parsed"); print(df.describe().round(1).T[["count","mean","std","min","max"]])
