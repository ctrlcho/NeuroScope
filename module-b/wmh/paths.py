"""데이터 폴더 찾기.

환경마다 데이터 위치가 다르다.
그래서 경로를 코드에 박지 않고 후보를 순서대로 찾아본다.
"""
from __future__ import annotations

import glob
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 프로젝트 루트
REF_PATH = os.path.join(HERE, "wmh", "ref_o3.json")
NORM_PATH = os.path.join(HERE, "wmh", "norm_model_o3.json")


def _candidates() -> list:
    cands = [
        os.path.join(HERE, "..", "disc1"),        # 프로젝트 옆 (ku/disc1) ← 실제 배치
        os.path.join(HERE, "disc1"),              # 프로젝트 안
    ]
    return [os.path.normpath(c) for c in cands if c]


def has_subjects(path: str) -> bool:
    return bool(glob.glob(os.path.join(path, "OAS1_*_MR*")))


def data_root(explicit: str | None = None) -> str:
    """OASIS 피험자 폴더가 실제로 들어 있는 첫 후보를 돌려준다.

    못 찾으면 무엇을 찾아봤는지 그대로 보여주고 멈춘다
    (예전에는 빈 폴더를 그냥 받아들여 '대조군 0명' 같은 엉뚱한 에러가 났다).
    """
    # OASIS_ROOT 를 직접 지정했다면 그것만 쓴다. 틀렸을 때 조용히 다른 데를
    # 뒤지면 "왜 내가 준 경로를 안 읽지?" 하고 더 헷갈린다.
    explicit = explicit or os.environ.get("OASIS_ROOT")
    if explicit:
        explicit = os.path.expanduser(explicit)
        if not has_subjects(explicit):
            raise SystemExit(
                f"\n[데이터 없음] 지정한 경로에 OAS1_* 폴더가 없습니다:\n"
                f"  {explicit}\n\n"
                "OASIS_ROOT 환경변수나 --root 값을 확인해 주세요. "
                "disc1 폴더 안에 OAS1_0001_MR1 같은 폴더들이 바로 보여야 합니다.\n")
        return explicit

    tried = _candidates()
    for c in tried:
        if has_subjects(c):
            return c
    raise SystemExit(
        "\n[데이터 없음] OASIS-1 피험자 폴더(OAS1_0001_MR1 …)를 찾지 못했습니다.\n"
        "찾아본 곳:\n" + "".join(f"  - {c}\n" for c in tried) +
        "\n해결: 데이터 폴더 경로를 알려주세요.\n"
        "  OASIS_ROOT=/경로/disc1 python3 scripts/prep_cache.py 40\n"
        "  또는  python3 run.py OAS1_0031_MR1 --root /경로/disc1\n")
