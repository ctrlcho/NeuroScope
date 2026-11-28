#!/usr/bin/env python3
"""MICCAI WMH Segmentation Challenge 2017 데이터 내려받기.

데이터는 DataverseNL 에 CC-BY-NC-4.0 으로 공개되어 있다 (신청, 로그인 불필요).
  DOI  https://doi.org/10.34894/AECRSD
  논문 Kuijf et al., IEEE TMI 38(11):2556-2568, 2019

전체 8.76 GB / 1,791 파일. 폴더별로 골라 받을 수 있다.

  training/                3.1 GB  60명 (Utrecht 20, Amsterdam 20, Singapore 20)
  test/                    5.7 GB  110명
  additional_annotations/  2 MB    관찰자 2명(o3, o4)의 추가 주석: 관찰자 간 일치도 계산용
  readme.pdf               6 MB

사용법
  python3 scripts/download_wmh.py --list                 # 폴더별 용량만 확인
  python3 scripts/download_wmh.py training               # 학습셋만 (권장 시작점)
  python3 scripts/download_wmh.py training additional_annotations
  python3 scripts/download_wmh.py --all                  # 전부

이어받기 됩니다. 중간에 끊겨도 다시 실행하면 이미 받은 파일은 건너뜁니다.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error

DOI = "doi:10.34894/AECRSD"
BASE = "https://dataverse.nl"
LIST_URL = f"{BASE}/api/datasets/:persistentId/versions/1.0/files?persistentId={DOI}&limit=3000"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "wmh_challenge")


def fetch_index():
    with urllib.request.urlopen(LIST_URL, timeout=120) as r:
        return json.load(r)["data"]


def human(b):
    for u in ("B", "KB", "MB", "GB"):
        if b < 1024 or u == "GB":
            return f"{b:.1f} {u}"
        b /= 1024


def entries(files):
    out = []
    for f in files:
        df = f.get("dataFile", {})
        out.append({
            "id": df.get("id"),
            "name": df.get("filename", ""),
            "dir": f.get("directoryLabel", ""),
            "size": df.get("filesize", 0),
            "md5": df.get("md5") or df.get("checksum", {}).get("value", ""),
        })
    return out


def download(e, outdir, retries=3):
    rel = os.path.join(e["dir"], e["name"]) if e["dir"] else e["name"]
    dest = os.path.join(outdir, rel)
    if os.path.exists(dest) and os.path.getsize(dest) == e["size"]:
        return "skip", 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{BASE}/api/access/datafile/{e['id']}"
    for attempt in range(retries):
        try:
            tmp = dest + ".part"
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            os.replace(tmp, dest)
            return "ok", os.path.getsize(dest)
        except (urllib.error.URLError, TimeoutError, OSError) as ex:
            if attempt == retries - 1:
                return f"fail ({ex})", 0
            time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description="WMH Challenge 2017 데이터 다운로드")
    ap.add_argument("folders", nargs="*",
                    help="받을 최상위 폴더 (training / test / additional_annotations)")
    ap.add_argument("--all", action="store_true", help="전부 받기")
    ap.add_argument("--list", action="store_true", help="폴더별 용량만 출력")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"저장 위치 (기본: {DEFAULT_OUT})")
    a = ap.parse_args()

    print("파일 목록 조회 중...", flush=True)
    idx = entries(fetch_index())
    tops = {}
    for e in idx:
        t = (e["dir"].split("/")[0] if e["dir"] else "(root)")
        s = tops.setdefault(t, {"n": 0, "b": 0})
        s["n"] += 1
        s["b"] += e["size"]

    print(f"\n전체 {len(idx)}개 파일, {human(sum(e['size'] for e in idx))}\n")
    for t, s in sorted(tops.items(), key=lambda kv: -kv[1]["b"]):
        print(f"  {t:26s} {s['n']:5d}개  {human(s['b']):>9s}")
    if a.list:
        print("\n받을 폴더를 인자로 주세요. 예: python3 scripts/download_wmh.py training")
        return

    want = list(tops) if a.all else a.folders
    if not want:
        print("\n받을 폴더를 지정하세요 (--all 로 전부). --list 로 목록만 볼 수 있습니다.")
        return
    bad = [w for w in want if w not in tops]
    if bad:
        raise SystemExit(f"\n없는 폴더: {bad}\n가능: {sorted(tops)}")

    sel = [e for e in idx
           if (e["dir"].split("/")[0] if e["dir"] else "(root)") in want]
    total = sum(e["size"] for e in sel)
    print(f"\n-> {a.out}\n   {len(sel)}개 파일, {human(total)} 받습니다\n")
    os.makedirs(a.out, exist_ok=True)

    done = ok = skipped = failed = 0
    t0 = time.time()
    for i, e in enumerate(sel, 1):
        status, n = download(e, a.out)
        done += n
        if status == "ok":
            ok += 1
        elif status == "skip":
            skipped += 1
        else:
            failed += 1
            print(f"  [!] {e['dir']}/{e['name']}  {status}", flush=True)
        if i % 20 == 0 or i == len(sel):
            el = time.time() - t0
            print(f"  {i}/{len(sel)}  받음 {human(done)}  "
                  f"({ok} 신규 / {skipped} 건너뜀 / {failed} 실패)  {el:.0f}s", flush=True)

    print(f"\n완료: 신규 {ok}, 건너뜀 {skipped}, 실패 {failed}")
    if failed:
        print("실패한 파일은 스크립트를 다시 실행하면 이어받습니다.")
    print(f"\n출처 표기 의무(CC-BY-NC-4.0):")
    print("  Kuijf et al., IEEE Transactions on Medical Imaging 38(11):2556-2568, 2019")
    print("  https://doi.org/10.34894/AECRSD")


if __name__ == "__main__":
    main()
