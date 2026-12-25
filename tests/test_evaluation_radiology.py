"""离线计分只用合成候选、结果和人工批注。"""
import json
from types import SimpleNamespace

import pytest

from evaluation.radiology import evaluate, main
from schemas.radiology_reading import PatternCandidate


def _run(run, patterns, choice, *, mode="full", image=True, count=0, case="D1", pair=None, digest=None):
    items = {}
    for i, name in enumerate(patterns, 1):
        parts = name.split("+")
        items[f"P{i}"] = PatternCandidate(
            pattern=name if len(parts) == 1 else "混合型", components=parts if len(parts) > 1 else [],
            supporting_fact_ids=["CT1"], rationale="合成征象", reconsider_if="复核后该征象不成立",
        )
    return SimpleNamespace(
        run_id=run, case_id=case, pair_id=pair, ablation_mode=mode, task_digest=digest,
        initial_opinions={"radiology": SimpleNamespace(pattern_map=items)},
        decision=SimpleNamespace(pattern_choice=choice),
        metrics=SimpleNamespace(has_hrct=image, recheck_calls_by_specialty={"radiology": count}),
    )


def test_rank_change_correctable_only_when_initially_wrong_and_within_set():
    rows = [
        _run("one", ["UIP型", "NSIP型"], "P1", count=1),
        _run("two", ["NSIP型", "UIP型"], "P2", count=2),
        _run("three", ["UIP型", "BIP型"], "P2"),
        _run("four", ["NSIP型", "OP型", "UIP型"], "P1"),
        _run("five", ["可能UIP型"], "P1"),
        _run("six", [], None, mode="usual"),
        _run("seven", [], None, mode="usual", image=False),
    ]
    data = evaluate(rows, {"D1": "UIP"}, {"two": [True, False]})
    full = data["groups"]["full"]
    assert full["runs"] == 5 and full["distinct_cases"] == 1
    assert [full[f"top{n}"]["n"] for n in range(1, 4)] == [2, 3, 4]
    assert full["final_correct"]["n"] == 2
    assert full["transitions"] == {"retained": 1, "regressed": 1, "corrected": 1, "still_incorrect": 2}
    assert full["correction"]["rate"] == pytest.approx(1 / 3)
    assert full["retention"]["rate"] == full["regression"]["rate"] == 0.5
    assert full["correctable_success"]["rate"] == 0.5
    assert full["missing_candidate"]["n"] == 1
    assert full["review_coverage"]["rate"] == pytest.approx(2 / 3)
    assert full["recheck_effectiveness"]["rate"] == 0.5
    usual = data["groups"]["usual"]
    assert usual["no_image"] == usual["undetermined"] == usual["no_candidates"] == 1
    assert usual["missing_candidate"]["rate"] == 1.0
    assert usual["correctable_success"]["rate"] is None
    assert usual["recheck_effectiveness"]["rate"] is None


def test_mixed_is_an_indivisible_set_and_unmarked_rechecks_stay_unknown():
    traces = [_run("one", ["UIP型", "NSIP型"], "P1", count=1),
              _run("two", ["UIP型+NSIP型"], "P1"),
              _run("three", ["NSIP型+UIP型+OP型"], "P1")]
    summary = evaluate(traces, {"D1": " NSIP ＋ UIP "}, {"one": [None]})["groups"]["full"]
    assert summary["final_correct"]["n"] == summary["top3"]["n"] == 1
    assert summary["review_coverage"]["rate"] == 0 and summary["recheck_effectiveness"]["d"] == 0
    missing = evaluate(traces, {})["groups"]["full"]
    assert missing["no_reference"] == 3 and missing["final_correct"]["rate"] is None
    assert evaluate(traces, {"D1": None})["groups"]["full"] == missing


def test_component_overlap_does_not_replace_exact_matching_or_fill_missed_labels():
    traces = [
        _run("a", ["BIP型", "UIP型"], "P2"),
        _run("b", ["NSIP型+OP型"], "P1"),
        _run("c", ["NSIP型+UIP型"], "P1"),
        _run("d", ["可能UIP型"], "P1"),
        _run("e", [], None),
        _run("f", ["UIP型"], None),
        _run("g", [], None, image=False),
        _run("h", ["UIP型"], "P1", case="unlabelled"),
    ]
    data = evaluate(traces, {"D1": "UIP+NSIP"})
    group = data["groups"]["full"]
    assert group["top1"]["n"] == group["top3"]["n"] == group["final_correct"]["n"] == 1
    for key, n in (("top1_component", 3), ("any_candidate_component", 4), ("final_component", 3)):
        assert group[key] == {"n": n, "d": 6, "rate": n / 6}
        assert key not in data["rows"][-1] and key not in data["rows"][-2]
    assert data["rows"][0]["final_component"] and not data["rows"][0]["final_correct"]


def test_pairwise_stability_only_within_case_arm_and_matching_task_even_without_labels():
    traces = [
        _run("a", ["NSIP型+UIP型", "OP型"], "P2", pair="first"),
        _run("b", ["OP型", "UIP型+NSIP型"], "P1", pair="second"),
        _run("c", ["UIP型", "NSIP型", "OP型"], None),
        _run("d", [], None),
        _run("e", ["UIP型"], "P1", case="D2", digest="same"),
        _run("f", ["UIP型"], "P1", case="D2", digest="same"),
        _run("g", [], None, image=False),
        _run("h", ["UIP型"], "P1", digest="different"),
        _run("i", ["NSIP型+UIP型", "OP型"], "P1", mode="usual", pair="first"),
    ]
    groups = evaluate(traces, {})["groups"]
    stats = groups["full"]["stability"]
    assert stats["distinct_cases"] == 2 and stats["runs"] == 6 and stats["pairs"] == 7
    assert stats["no_candidates"] == 1 and stats["undetermined"] == 2
    assert stats["top1"] == {"n": 1, "d": 4, "rate": 0.25}
    assert stats["candidate_set"] == {"n": 2, "d": 4, "rate": 0.5}
    assert stats["final"] == {"n": 2, "d": 2, "rate": 1.0}
    assert groups["full"]["final_component"]["rate"] is None
    assert groups["usual"]["stability"]["pairs"] == 0
    assert groups["usual"]["stability"]["top1"]["rate"] is None
    with pytest.raises(ValueError, match="独立重复"):
        evaluate([*traces, _run("extra", ["OP型"], "P1", pair="first")], {})


def test_two_empty_results_are_not_agreement():
    group = evaluate([_run("a", [], None), _run("b", [], None)], {"D1": "OP"})["groups"]["full"]
    stats = group["stability"]
    assert stats["pairs"] == 1 and stats["no_candidates"] == 2
    for key in ("top1", "candidate_set", "final"):
        assert stats[key] == {"n": 0, "d": 0, "rate": None}
    assert group["any_candidate_component"] == {"n": 0, "d": 2, "rate": 0.0}


def test_invalid_references_annotations_or_duplicate_runs_do_not_produce_false_metrics():
    single = _run("one", ["OP型"], "P1", count=1)
    with pytest.raises(ValueError, match="重复"):
        evaluate([single, single], {"D1": "OP"})
    for invalid in ("UIP+UIP", "其他疾病", "无法归类", "混合型（UIP型）"):
        with pytest.raises(ValueError):
            evaluate([single], {"D1": invalid})
    for invalid in ({"one": [1]}, {"one": []}, {"one": [True, False]}, {"wrong": [True]}):
        with pytest.raises(ValueError, match="批注"):
            evaluate([single], {"D1": "OP"}, invalid)
    with pytest.raises(ValueError, match="候选"):
        evaluate([_run("invalid", ["OP型"], "P2")], {"D1": "OP"})


def test_cli_validates_input_traces_without_touching_their_contents(tmp_path, capsys):
    from tests.test_mdd_orchestrator_workflow import _StubCTSession
    from tests.test_metacognition import run

    trace = run("full", ct=_StubCTSession())
    path, refs = tmp_path / "audit_trace.json", tmp_path / "labels.json"
    refs.write_text(json.dumps({trace.case_id: "NSIP"}))
    payload = trace.model_dump_json()
    path.write_text(payload)
    args = ["--references", str(refs), str(path)]
    capsys.readouterr()
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["groups"]["full"]["scored"] == 1 and path.read_text() == payload
    assert "clinical_summary" not in json.dumps(report)
    path.write_text('{"case_id":"SENSITIVE"}')
    with pytest.raises(SystemExit):
        main(args)
    output = capsys.readouterr()
    assert not output.out and "SENSITIVE" not in output.err and "完整性" in output.err
