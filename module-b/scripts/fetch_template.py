#!/usr/bin/env python3
"""MNI152 템플릿과 뇌 마스크를 `templates/` 로 받는다 (11 MB, 한 번만).

두개골 제거에 쓴다. 출처: muschellij2/MNITemplate (FSL MNI152 재배포).
"""
import os
import sys
import urllib.request

BASE = ("https://raw.githubusercontent.com/muschellij2/MNITemplate/"
        "master/inst/extdata")
FILES = ["MNI152_T1_1mm.nii.gz", "MNI152_T1_1mm_Brain_Mask.nii.gz"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")

os.makedirs(OUT, exist_ok=True)
for f in FILES:
    dest = os.path.join(OUT, f)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"이미 있음: {f}")
        continue
    print(f"받는 중: {f} ...", end="", flush=True)
    urllib.request.urlretrieve(f"{BASE}/{f}", dest)
    print(f" {os.path.getsize(dest)/1e6:.1f} MB")
print(f"\n-> {OUT}")
