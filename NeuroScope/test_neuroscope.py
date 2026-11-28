import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neuroscope import near_cutoff_note, status, summarize


def test_status():
    assert status(-2.0, False, "위축 의심") == "위축 의심"
    assert status(-1.2, False, "위축 의심") == "경계"
    assert status(-0.5, False, "위축 의심") == "정상 범위"
    assert status(2.0, True, "많음") == "많음"
    assert status(1.2, True, "많음") == "경계"
    assert status(None, True, "많음") is None


def test_summarize():
    a = {"normative": {"z": -2.3, "percentile": 1.1, "near_cutoff": False, "age_in_range": True},
         "qc": {"usable": True}, "icv": {"cm3": 1400.0}}
    b = {"normative": {"z": 1.9, "percentile": 97.0}, "qc": {"usable": True, "flags": []},
         "wmh": {"lesion_volume_ml": 14.0}, "input": {"scanner": "?"}}
    s = summarize(a, b, None, {"C": "x"}, "TrioTim")
    assert s["hippocampus"]["status"] == "위축 의심"
    assert s["wmh"]["status"] == "많음"
    assert s["ventricle"]["status"] is None and s["ventricle"]["usable"] is False
    assert len(s["findings"]) == 2
    assert "모듈 C 실행 실패" in s["warnings"]
    if s["composite"] is not None:
        assert set(s["composite"]["missing"]) <= {"뇌실"} and s["composite"]["z"] > 1.645
        assert any("종합 점수에서" in w for w in s["warnings"]) == bool(s["composite"]["missing"])
    assert summarize(None, b, None, {}, None)["composite"] is None
    assert s["headline"] == "범위 밖 2개(해마, 백질 병변) / 사용 불가 1개(뇌실)"
    a2 = {"normative": {"z": -0.6, "percentile": 27.4, "near_cutoff": True, "age_in_range": True},
          "qc": {"usable": True}}
    s2 = summarize(a2, None, None, {}, None)
    assert any("판정선(-1)" in n and "'경계'" in n for n in s2["notes"])
    assert not any("근처" in w for w in s2["warnings"])
    assert "'위축 의심'" in near_cutoff_note(-1.5) and "'경계'" in near_cutoff_note(-1.8)
    assert any("FLAIR json" in w for w in s["warnings"])
    a["qc"]["usable"] = False
    assert len(summarize(a, b, None, {}, None)["findings"]) == 1
    c = {"normative": {"z": 2.0, "percentile": 97.7}, "ventricle_volume_ml": 15.0,
         "qc_flags": ["small_ventricle", "detached_parts"], "needs_review": True}
    assert summarize(None, None, c, {}, None)["ventricle"]["usable"] is True
    w = summarize(None, None, c, {}, None)["warnings"]
    assert not any("small_ventricle" in x for x in w) and any("조각" in x for x in w)
    c["qc_flags"].append("unusual_brain_mask_volume")
    assert summarize(None, None, c, {}, None)["ventricle"]["usable"] is False


def test_figure_missing_module():
    import json
    import tempfile
    from summary_figure import render
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "example_report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    rep["B_wmh"] = None
    rep["summary"]["wmh"] = {"z": None, "percentile": None, "status": None, "usable": False}
    rep["A_hippocampus"]["normative"].update(z=None, expected_mm3=None)
    rep["summary"]["hippocampus"].update(z=None, percentile=None, status=None)
    with tempfile.TemporaryDirectory() as d:
        render(rep, os.path.join(d, "summary.png"))
        assert os.path.getsize(os.path.join(d, "summary.png")) > 0


def test_analyze_steps():
    import json
    import tempfile
    import neuroscope as ns
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "example_report.json"), encoding="utf-8") as f:
        ex = json.load(f)
    saved = ns.run_a, ns.run_b, ns.run_c
    ns.run_a = lambda *a: ex["A_hippocampus"]
    ns.run_b = lambda *a: ex["B_wmh"]
    ns.run_c = lambda *a: 1 / 0
    try:
        with tempfile.TemporaryDirectory() as d:
            steps = [s for s, _ in ns.analyze_steps("t1.nii.gz", "flair.nii.gz", 76, "F", "s", d, "TrioTim")]
            res = ns._load(os.path.join(d, "result.json"))
    finally:
        ns.run_a, ns.run_b, ns.run_c = saved
    assert steps == ["A", "C", "B", "done"]
    assert list(res["errors"]) == ["C"] and res["summary"]["hippocampus"]["status"] == "위축 의심"
    assert res["input"]["flair"] == "flair.nii.gz"


if __name__ == "__main__":
    test_status()
    test_summarize()
    test_figure_missing_module()
    test_analyze_steps()
    print("통과")
