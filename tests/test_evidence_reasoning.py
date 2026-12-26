"""使用合成观察检查跨专科的候选边界、比较依据、版本核对和终判。"""
import json
from itertools import combinations
from types import SimpleNamespace

import pytest

from mdd_orchestrator.reasoning import active_fact_ids
from mdd_orchestrator.strategies import validate_tasks
from mdd_orchestrator.strategy_materials import analysis_input, shared_facts
from schemas.comparison import PairComparison, check_pairs, check_pattern_question, validate_diagnoses
from schemas.mdd_state import EvidenceSynthesis
from schemas.specialist_opinion import SpecialistOpinion
from schemas.strategies import METHODS
from tests.test_meta_integrity import _read
from tests.test_meta_strategies import make_state, task
from tests.test_metacognition import _StubCTSession, _specialist_model, run

NAMES = ["P1", "P2", "P3"]


def pairs(order):
    return [
        dict(left=a, right=b, preferred=a, left_ids=["CT" + a[1:]], right_ids=["CT" + b[1:]],
             rationale="分布解释不同，依实际观察选择。", reconsider_if="原分布被核实为伪影。")
        for a, b in combinations(order, 2)
    ]


def initial():
    state = make_state()
    shared = state["shared_state"]
    raw = shared.initial_opinions["radiology"].model_dump()
    raw["pattern_candidates"] = [
        dict(pattern=name, supporting_fact_ids=[f"CT{i}"], rationale="初评私有理由",
             reconsider_if="征象不再成立")
        for i, name in enumerate(["UIP型", "NSIP型"], 1)
    ]
    raw["pattern_comparisons"] = pairs(NAMES[:2])
    opinion = SpecialistOpinion.model_validate(raw)
    shared.initial_opinions["radiology"] = shared.latest_opinions["radiology"] = opinion
    return state


def test_complete_pairwise_coverage_cycles_and_unavailable_facts():
    entries = [PairComparison(**p) for p in pairs(NAMES)]
    check_pairs(NAMES, entries, ["CT1", "CT2", "CT3"])
    with pytest.raises(ValueError, match="缺少.*P2.*P3"):
        check_pairs(NAMES, entries[:-1])
    with pytest.raises(ValueError, match="重复"):
        check_pairs(NAMES, entries + [entries[0]])
    with pytest.raises(ValueError, match="不可见"):
        check_pairs(NAMES, entries, ["CT1", "CT3"])
    entries[1].preferred = "P3"
    with pytest.raises(ValueError, match="循环"):
        check_pairs(NAMES, entries)
    with pytest.raises(ValueError, match="区分依据"):
        PairComparison(**(pairs(NAMES)[0] | dict(common_ids=["CT1"], left_ids=[])))
    with pytest.raises(ValueError, match="重复.*CT1"):
        PairComparison(**(pairs(NAMES)[0] | dict(common_ids=["CT1"])))


def test_no_preference_still_needs_a_reason():
    data = pairs(NAMES)[0] | dict(preferred="")
    with pytest.raises(ValueError, match="未决条件"):
        PairComparison(**data)
    assert PairComparison(**data, unresolved=["关键检查尚未完成"]).preferred is None


def test_esophageal_diameter_percentile_is_not_a_pattern():
    check_pattern_question("食管短轴内切径（P90分别为 8.0/9.0 mm）", [])
    check_pattern_question("P90 10 毫米", [])
    for text in ("P90 是新增候选吗？", "P03 10 mm", "P90 10 mm，应改判为 P4 吗？"):
        with pytest.raises(ValueError, match="影像候选编号"):
            check_pattern_question(text, [])


def test_common_finding_is_not_two_independent_primary_diagnoses():
    diagnoses = [SimpleNamespace(diagnosis=x, priority="primary", supporting_fact_ids=["F1"]) for x in ("甲", "乙")]
    comparison = PairComparison(left="甲", right="乙", coexisting=True, preferred=None, common_ids=["F1"],
                                rationale="共同相容", reconsider_if="新证据可区分")
    with pytest.raises(ValueError, match="并存病因"):
        validate_diagnoses(3, diagnoses, [comparison], {}, None, facts={"F1"})


def test_no_reranking_on_a_tie_or_referencing_a_withdrawn_observation():
    rad = initial()["shared_state"].initial_opinions["radiology"]
    comparison, = pairs(["P2", "P1"])
    data = dict(pattern_choice="P2", pattern_order=["P2", "P1"], pattern_reason="分布可解释",
                pattern_fact_ids=["CT2"], pattern_comparisons=[comparison])
    assert EvidenceSynthesis(**data).selected_pattern(rad, ["CT1", "CT2"]).pattern == "NSIP型"
    with pytest.raises(ValueError, match="不可见"):
        EvidenceSynthesis(**data).selected_pattern(rad, ["CT1"])
    # 两项共同相容的影像所见加病史，不能替代改排所需的形态区分依据。
    indirect = comparison | dict(left_ids=["H1"], common_ids=["CT2"])
    with pytest.raises(ValueError, match="直接图像观察"):
        EvidenceSynthesis(**(data | dict(pattern_comparisons=[indirect]))).selected_pattern(rad, ["CT1", "CT2", "H1"])
    comparison.update(preferred=None, unresolved=["不能区分"])
    with pytest.raises(ValueError, match="改动初评首选"):
        EvidenceSynthesis(**data).selected_pattern(rad, ["CT1", "CT2"])


def test_blind_comparison_receives_only_unordered_names_and_remaining_evidence():
    state = initial()
    shared = state["shared_state"]
    for method in ("differentiate", "premise"):
        request = task(method, subject="pattern", independent=True, question="现有观察如何支持各项解释？",
                       sources=["CT1"], hypotheses=["P1", "P2"], withdraw=["CT1"] if method == "premise" else [])
        validate_tasks([request], shared=shared, enabled=METHODS, issue_ids=["i1"], history=[])
        data, ids, _ = analysis_input(request, shared, [], {}, state["raw_ct_observations"])
        assert data["hypotheses"] == (["NSIP型"] if method == "premise" else ["NSIP型", "UIP型"])
        text = json.dumps(data, ensure_ascii=False)
        assert all(value not in text for value in ("初评私有理由", "P1", "P2", "团队转述"))
        if method == "premise":
            assert "CT1" not in ids and "网格" not in text


@pytest.mark.parametrize("request_data", [
    dict(owner="radiology", question="为什么不是第三个模式 P3？"),
    dict(owner="radiology", question="为什么不选择 OP 型？"),
    dict(owner="radiology", hypotheses=["新的病因"]),
    dict(method="hypothesize", subject="pattern"),
    dict(method="differentiate", subject="pattern", hypotheses=["P1", "P3"]),
    dict(method="differentiate", hypotheses=["UIP型", "NSIP型"]),
    dict(method="differentiate", subject="pattern", independent=True, question="为何选择 P2？"),
])
def test_strategy_cannot_bypass_pattern_or_blinding_boundaries(request_data):
    with pytest.raises(ValueError):
        validate_tasks([task(**request_data)], shared=initial()["shared_state"], enabled=METHODS,
                       issue_ids=["i1"], history=[])


def test_allowed_question_and_full_mixed_candidate_cannot_be_split_or_combined():
    options = [SimpleNamespace(label="混合型（UIP型 + NSIP型）")]
    check_pattern_question("两种异常是否分布于同一肺区？", options)
    check_pattern_question("P1 的观察条件能否核实？", options)
    with pytest.raises(ValueError):
        check_pattern_question("能否单独改判为 NSIP 型？", options)
    with pytest.raises(ValueError):
        check_pattern_question("请解释 UIP+NSIP", [SimpleNamespace(label="UIP型"), SimpleNamespace(label="NSIP型")])


def test_withdrawn_and_limited_ct_references_have_same_scope_for_all_groups():
    shared = initial()["shared_state"]
    rad = shared.latest_opinions["radiology"]
    shared.latest_opinions["radiology"] = rad.model_copy(update={"objective_findings": rad.objective_findings[:1]})
    reply = SimpleNamespace(query_id="x", target_specialty="radiology", status="limited_by_exam",
                            supporting_fact_ids=["CT2"], answer="方法受限")
    shared.arbitration_rounds = [SimpleNamespace(responses=[reply])]
    for status in ("not_recorded", "limited_by_exam", "excluded", "confirmed"):
        reply.status = status
        refs = active_fact_ids(shared.latest_opinions, shared.arbitration_rounds, None)
        assert set(shared_facts(shared)) == refs
        assert "CT1" in refs and ("CT2" in refs) == (status in ("confirmed", "excluded"))


@pytest.mark.parametrize("mode", ["base", "feedback", "compare", "full"])
def test_team_moves_third_candidate_to_first_and_monitor_checks_changes(mode):
    observed = []

    def hook(result, data, messages, info):
        schema = str(info.output_tools[0].parameters_json_schema)
        assert "support_strength" not in schema and "pattern_synthesis" not in str(data)
        if "reviewed_stage" in result:
            first = data["version"] == 1
            order = NAMES if first else ["P3", "P2", "P1"]
            result["synthesis"].update(pattern_choice=order[0], pattern_order=order,
                                       pattern_fact_ids=["CT1" if first else "CT3"],
                                       pattern_reason="重新比较分布与形态。", pattern_comparisons=pairs(order))
        if "selected" in result and data["state"]["version"] == 1:
            result.update(stop_reason="", revision="回到原始分布比较第三项")
        if "findings" in result and data.get("before"):
            observed.append(data["after"]["changes"])
        return result

    trace = run(mode, hook, ct=_StubCTSession(), overrides={
        "radiology": _specialist_model("radiology", patterns=("OP型", "NSIP型", "UIP型"))
    })
    assert trace.initial_opinions["radiology"].pattern_map["P1"].pattern == "OP型"
    assert trace.decision.pattern_choice == "P3" and trace.decision.working_pattern == "UIP型"
    assert trace.radiology_reading_latest.pattern_synthesis.supporting_fact_ids == ["CT3"]
    changes = trace.metacognition.states[1].changes
    assert "影像取舍" in changes["判断与行动条件"] and "鉴别依据及前提" in changes
    assert observed == ([changes] if mode in ("feedback", "full") else [])
    assert [c.label for c in trace.metrics.llm_calls].count("radiology:reading_sheet") == 1
    with pytest.raises(ValueError, match="变化记录"):
        _read(trace, lambda raw: raw["metacognition"]["states"][1].update(changes={}))


@pytest.mark.parametrize("mode", ["usual", "base", "feedback", "compare", "full"])
def test_stage3_end_to_end_with_admission_only_guideline_and_explicit_deferral(mode):
    from pydantic_ai.models.function import FunctionModel

    from tests.admission_fixtures import assessment
    from tests.meta_fixtures import models
    from tests.test_meta_alignment import _search
    from tests.test_meta_final import _therapy

    candidate = dict(diagnosis="合成病因", priority="primary", rationale="已取得所需记录。",
                     supporting_fact_ids=["S1"], supporting_specialties=["pulmonology"])
    proof = assessment(candidate["diagnosis"], "S1")
    proof.cases[0].guideline_ids = ["chk-wf-01"]
    strategy = _therapy() | dict(medications=[], withholding_reason="暂缺安全信息，复核后评估。")

    def hook(result, data, messages, info):
        if "reviewed_stage" in result:
            result.update(reviewed_stage=3, ordered_diagnoses=[candidate], admission=proof.model_dump(),
                          plan_if_stop="病因已确认，待复核后再定用药。")
        if "reopen" in result:
            assert "chk-wf-01" in data["guideline_passages"]
            result.update(treatment_guidance=strategy)
        if "final_stage" in result:
            result.update(final_stage=3, stage_rationale="病因已确认，仍需复核用药条件。",
                          conclusions=[candidate], admission=proof.model_dump(), treatment_guidance=strategy)
        return result

    normal = models(hook)["chair"]

    def respond(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if len(messages) == 1 and ("reviewed_stage" in props or "final_stage" in props):
            return _search()
        return normal.function(messages, info)

    trace = run(mode, hook, overrides={"chair": FunctionModel(respond)})
    assert not trace.metrics.has_hrct and trace.decision.final_stage == 3
    assert trace.decision.cited_guideline_ids == ["chk-wf-01"]
    assert trace.decision.treatment_guidance.withholding_reason and not trace.decision.treatment_guidance.medications
    with pytest.raises(ValueError, match="采信指南清单"):
        _read(trace, lambda raw: raw["decision"].update(cited_guideline_ids=["未实际采用的片段"]))


def test_whole_mixed_options_can_be_compared_by_name_or_id_without_splitting_or_joining():
    options = [SimpleNamespace(label="混合型（UIP型 + NSIP型）"), SimpleNamespace(label="OP型")]
    for text in ("P1 和 P2 的区别？", "混合型（UIP型 + NSIP型）与 OP 型有哪些不同？",
                 "P1 为混合型，与 P2 的区别？", "混合型 P1 的两个区域都能观察，P2 依据不足",
                 "混合型（UIP型 + NSIP型）相对 OP 型有哪些不足？", "UIP合并NSIP样混合模式"):
        check_pattern_question(text, options)
    for text in ("P1+P2 这个模式如何？", "是 UIP 还是 NSIP？", "P03 的分布呢？",
                 "P1 是混合型，单列 NSIP 和 UIP 如何？", "UIP+NSIP 与 OP+NSIP", "P1合并P2"):
        with pytest.raises(ValueError):
            check_pattern_question(text, options)
    separate = [SimpleNamespace(label="UIP型"), SimpleNamespace(label="OP型")]
    check_pattern_question("P1 和 P2 尚不能区分。上叶另见混合型肺气肿。", separate)
    check_pattern_question("比较 P1 与 P2，初评没有提名混合模式。", separate)
    check_pattern_question("UIP 和 NSIP 的混合型", options)
    with pytest.raises(ValueError):
        check_pattern_question("请看 P1 和 P2 的混合型", separate)
    with pytest.raises(ValueError):
        check_pattern_question("请看 UIP 和 OP 的混合型", separate)


def test_abstention_requires_explicit_loss_of_every_candidate_not_a_tie():
    initial_op = initial()["shared_state"].initial_opinions["radiology"]
    result = EvidenceSynthesis(pattern_order=["P1", "P2"], pattern_reason="原始所见均已撤回。",
                               pattern_comparisons=[dict(left="P1", right="P2", preferred=None,
                                                         unresolved=["受限"], rationale="无法鉴别",
                                                         reconsider_if="补齐影像")])
    with pytest.raises(ValueError, match="逐项说明"):
        result.selected_pattern(initial_op, [])
    result.pattern_withdrawals = {"P1": "相应所见已撤回", "P2": "相应所见已撤回"}
    assert result.selected_pattern(initial_op, []) is None
    with pytest.raises(ValueError, match="实际反证"):
        result.selected_pattern(initial_op, ["CT1"])
    result.pattern_choice = "P1"
    result.pattern_fact_ids = ["CT1"]
    with pytest.raises(ValueError, match="不能同时成立"):
        result.selected_pattern(initial_op, ["CT1"])


def test_blind_specialists_ask_for_observations_without_nominating_image_patterns():
    for role in ("pulmonology", "rheumatology", "pathology"):
        data = dict(case_id="synthetic", specialty=role, clinical_summary="需要核对病变分布。")
        query = dict(target_specialty="radiology", clinical_context="有相应病史", question="病变分布于哪些区域？")
        SpecialistOpinion(**data, cross_specialty_queries=[query])
        with pytest.raises(ValueError, match="初评完整候选"):
            SpecialistOpinion(**data, cross_specialty_queries=[query | {"question": "为何不考虑 NSIP 型？"}])
