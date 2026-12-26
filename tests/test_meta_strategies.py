"""团队策略、真实模型边界、观察归属与转交。全部病例和服务均为合成。"""
from copy import deepcopy
import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.strategies import catalog, execute_batch, validate_tasks, verify_batch
from mdd_orchestrator.strategy_materials import analysis_input, shared_facts, source_groups
from schemas.case_views import ClinicalFact
from schemas.ct_observation import VisualObservation
from schemas.mdd_state import SharedMDDState
from schemas.specialist_opinion import SpecialistOpinion
from schemas.strategies import METHODS, Activity, Task
from tests.test_mdd_orchestrator_workflow import _make_views, _StubCTSession, _StubRetriever

JUDGMENT = {
    "issues": [{"id": "i1"}, {"id": "i2"}],
    "plan_if_stop": "团队转述病程",
    "limits": ["待核查的意见"],
}


def make_state():
    views = _make_views()
    facts = {"H1": "首次记载粉尘暴露于本月", "H2": "症状起于上年", "R1": "抗体检测阴性", "S1": "未经引用的私有原文"}
    for clinical in (views.pulmonology_view, views.rheumatology_view):
        clinical.clinical_facts = [
            ClinicalFact(fact_id=k, content=v, source_field=k, polarity="neutral") for k, v in facts.items()
        ] + [ClinicalFact(fact_id="S2", content="送检待回报", source_field="S2", polarity="pending")]

    def opinion(role, *candidates, observations=()):
        return SpecialistOpinion(
            case_id=views.case_id, specialty=role, clinical_summary=role + "的署名与倾向",
            objective_findings=[
                dict(dimension="检查", finding=text, supporting_fact_ids=refs) for text, refs in observations
            ],
            comparisons=[dict(left="方向甲", right="方向乙", left_ids=["H1"], right_ids=["H2"],
                              preferred="方向甲", rationale="原先先核对暴露", reconsider_if="病程改变")
                         ] if len(candidates) == 2 else [],
            differential_diagnoses=[
                dict(diagnosis=name, rationale="原先的推断", supporting_fact_ids=support,
                     opposing_fact_ids=against)
                for name, support, against in candidates
            ],
        )
    opinions = {
        "pulmonology": opinion("pulmonology", ("方向甲", ["H1"], ["R1"]), ("方向乙", ["H2"], []),
                               observations=[("粉尘暴露起于本月的复述", ["H1"])]),
        "rheumatology": opinion("rheumatology", ("方向丙", ["H1", "H2"], ["R1"])),
        "radiology": opinion("radiology", observations=[
            ("网格", ["CT1"]), ("索条", ["CT2"]), ("网格伴索条", ["CT1", "CT2"]),
        ]),
    }
    shared = SharedMDDState(
        case_id=views.case_id, source_facts=facts, pending_facts={"S2": "送检待回报"},
        base_anchors=views.radiology_view.base_anchors, ablation_mode="base", active_specialties=list(opinions),
        has_hrct=True, initial_opinions=opinions, latest_opinions=dict(opinions),
    )
    return dict(
        case_views=views, shared_state=shared,
        raw_ct_observations=[
            VisualObservation(obs_id=f"CT{n}", prompt="私有视觉提问", text="视觉原始回答", series_ref=f"series{n}",
                              kind="probe" if n > 1 else "overview") for n in (1, 2)
        ],
        ct_series=_StubCTSession().series_info, recheck_calls_by_specialty={}, retrieval_traces_by_role={},
        radiology_recheck_queries=[], radiology_recheck_responses=[], ct_probes_pass2=0,
    )


def task(method="verify", **kw):
    return Task(**(dict(
        id="a", issue_ids=["i1"], method=method, owner="chair", sources=["H1"],
        question="记录能否确定暴露时间？", purpose="只对主持人可见的期待",
    ) | kw))


def _reply(data):
    return ModelResponse(parts=[ToolCallPart("final_result", data)])


def _prompt(messages):
    return next(part.content for m in messages for part in m.parts if isinstance(part, UserPromptPart))


def run(tasks, roles, *, state=None, version=1, history=(), session=None, enabled=METHODS):
    state = state or make_state()
    before = deepcopy(state)
    events = execute_batch(
        tasks, version=version, judgment=JUDGMENT, state=state, history=history,
        enabled=enabled, retriever=_StubRetriever(), ct_session=session, max_ct_probes=2,
        role_models={k: FunctionModel(fn) for k, fn in roles.items()},
        role_configs={k: LLMParams(max_steps=4, max_retries=1) for k in roles},
    )
    verify_batch(tasks, [Activity.model_validate_json(a.model_dump_json()) for a in events],
                 shared=before["shared_state"], judgment=JUDGMENT, history=history, version=version,
                 views=before["case_views"], raw_ct=before["raw_ct_observations"], ct_series=before["ct_series"],
                 retrievals=state["retrieval_traces_by_role"], raw_ct_all=state["raw_ct_observations"])
    return events


@pytest.mark.parametrize("method,fields", [
    ("verify", dict(answer="仅首次记载，起始仍未知", status="not_recorded")),
    ("clarify", dict(scope="暴露", interpretation="首次记载", disagreement="实际暴露起点仍未知")),
    ("hypothesize", dict(course="可能有两个不同过程", proposals=[
        dict(name="新解释", sources=["H2"], explains="早期症状", weakened_by="明确的另一病因")
    ])),
    ("differentiate", dict(contrasts=[
        dict(name="方向甲", support=["H1"], against=["R1"], assessment="时间待核"),
        dict(name="方向乙", support=["H2"], against=[], assessment="能解释病程"),
    ], common=["CT1"], distinction="尚无法区分")),
    ("premise", dict(ordering="维持并列", dependencies="缺乏依据", action_conditions="核实病程后重评")),
])
@pytest.mark.parametrize("fresh", [False, True])
def test_selected_strategy_governs_materials_tools_and_result(method, fields, fresh):
    params = {"hypotheses": ["方向乙", "方向甲"]} if method == "differentiate" else {}
    if method == "premise":
        params.update(withdraw=["H1", "CT1"], question="若暂时撤去粉尘暴露和网格呢？")
    requested = task(method, independent=fresh, **params)
    state = make_state()
    received = []

    def chair(messages, info):
        text = _prompt(messages)
        data = json.loads(text)
        received.append(data)
        assert not any(t in text for t in ("视觉原始回答", "私有视觉提问", "私有原文", requested.purpose))
        assert set(fields) <= info.output_tools[0].parameters_json_schema["properties"].keys()
        if fresh or method == "premise":
            assert not info.function_tools
            assert "原先的推断" not in text and "待核查的意见" not in text
            assert "首次记载" not in text if method == "premise" else text.count("首次记载") == 1
            assert "抗体检测阴性" in text and "索条" in text
        if fresh:
            assert not any(t in text for t in ("署名与倾向", "pulmonology", "radiology", "团队转述", "待回报"))
        if method == "premise":
            assert not any(t in text for t in ("网格", "CT1", "粉尘", "H1", "方向甲"))
            assert ("remaining_claims" in data) != fresh
        elif method == "differentiate":
            assert data["hypotheses"] == ["方向乙", "方向甲"]
        elif method in ("hypothesize", "clarify") and not fresh:
            assert "团队转述病程" in text and "署名与倾向" in text
        return _reply(dict(sources=["H2"], **fields))

    action, = run([requested], {"chair": chair}, state=state)
    assert len(received) == 1
    assert action.analysis.sources == ["H2"] and action.queries == action.responses == []
    assert "H1" in shared_facts(state["shared_state"], [action])
    assert "H1" not in action.material_ids if method == "premise" else "H1" in action.material_ids
    with pytest.raises(ValueError, match="相同问题"):
        run([requested], {"chair": chair}, state=state, version=2, history=[action])


def test_projection_retains_independent_ct_records_and_excludes_failed_observation():
    state = make_state()
    shared = state["shared_state"]
    facts = shared_facts(shared)
    assert set(facts) == {"H1", "H2", "R1", "CT1", "CT2"}
    assert source_groups(shared)["CT1"] == source_groups(shared)["CT2"]
    state["raw_ct_observations"][0].usable = False
    data, ids, limits = analysis_input(task("hypothesize", independent=True), shared, [], {}, state["raw_ct_observations"])
    assert "CT1" not in ids and "CT2" in ids and limits
    assert "网格" not in str(data)
    assert data["hypotheses"] == sorted(set(data["hypotheses"]))


def test_no_new_hypothesis_and_no_safe_projection_are_real_outcomes():
    state = make_state()
    shared = state["shared_state"]
    request = task("premise", independent=True, withdraw=list(shared_facts(shared)))
    result, = run([request], {}, state=state)
    assert not result.analysis and result.limits and not result.material_ids
    received = []

    def specialist(messages, info):
        payload = _prompt(messages)
        assert "pulmonology的署名" in payload and "团队转述" not in payload
        assert "rheumatology的署名" not in payload and "CT1" not in payload
        received.append(payload)
        return _reply(dict(course="病程仍有多解", proposals=[], sources=["H1"]))

    result, = run([task("hypothesize", owner="pulmonology")], {"pulmonology": specialist}, state=state)
    assert len(received) == 1 and not result.analysis.proposals and not result.responses


@pytest.mark.parametrize("change", [
    dict(owner="pathology"), dict(owner="pulmonology", sources=["CT1"]), dict(owner="radiology", quantitative_only=True),
    dict(sources=["S2"]), dict(sources=["S1"]), dict(issue_ids=["i3"]), dict(owner="radiology", independent=True),
    dict(owner="pulmonology", reassess_by=["rheumatology"]), dict(question="监控建议改判，请支持？"),
    dict(owner="chair", required_ct_view="呼气相"), dict(method="premise"), dict(method="clarify", withdraw=["H2"]),
])
def test_unexecutable_or_disallowed_task_never_reaches_the_model(change):
    with pytest.raises(ValueError):
        run([task(**change)], {})
    enabled = ("verify", "clarify")
    assert set(catalog(enabled)) == set(enabled)
    with pytest.raises(ValueError, match="目录"):
        run([task("hypothesize")], {}, enabled=enabled)


def test_radiology_analysis_cannot_forward_inferences_as_verified_facts():
    comparison = task("differentiate", id="b", owner="radiology", sources=["CT1"],
                      hypotheses=["方向甲", "方向乙"], reassess_by=["pulmonology"])
    with pytest.raises(ValueError, match="任务 b.*differentiate.*reassess_by.*verify"):
        run([comparison], {})


def test_real_recheck_mixed_targets_and_dependent_reader_only_receive_verified_reply():
    session = _StubCTSession()
    state = make_state()
    first = task(owner="radiology", intent="verify_conflict", question="有无小叶中心结节？",
                 reassess_by=["pulmonology"], issue_ids=["i1", "i2"])
    second = task(id="b", owner="radiology", question="是否存在呼气受限？", reassess_by=["pulmonology"])
    observed = []

    def radiology(messages, info):
        text = _prompt(messages)
        assert "首次记载粉尘暴露" in text and "症状起于上年" not in text and "送检待回报" not in text
        assert "只对主持人可见" not in text and "pulmonology的署名" not in text
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("inspect_ct", dict(
                region="upper lobes", finding="centrilobular nodules", query_id="v1.1",
            ))])
        assert "CT3" in str(messages)
        return _reply(dict(responses=[
            dict(query_id="v1.1", target_specialty="radiology", status="excluded",
                 answer="未见小叶中心结节", supporting_fact_ids=["CT3"]),
            dict(query_id="v1.2", target_specialty="radiology", status="limited_by_exam", answer="时相不详"),
        ], updated_opinion=dict(
            objective_findings=[dict(dimension="上叶", finding="未见小叶中心结节", supporting_fact_ids=["CT3"])],
        )))

    def clinical(messages, info):
        text = _prompt(messages)
        observed.append(text)
        assert "未见小叶中心结节" in text and "时相不详" not in text and "CT3" in text and "视觉原始回答" not in text
        assert "只对主持人可见" not in text
        return _reply(dict(responses=[dict(
            query_id="v1.1.pulmonology", target_specialty="pulmonology", status="confirmed",
            answer="本科调整判断", supporting_fact_ids=["H1"],
        )], updated_opinion=dict(clinical_summary="调整后的署名")))

    roles = dict(radiology=radiology, pulmonology=clinical)
    one, two = run([first, second], roles, state=state, session=session)
    assert one.observations == ["CT3"] and len(session.asked) == 1 and "粉尘" not in session.asked[0]
    assert one.responses[-1].target_specialty == "pulmonology"
    assert len(two.responses) == 1 and "时相不详" in two.limits and len(observed) == 1
    assert state["ct_probes_pass2"] == 1 and "radiology_reading_dirty" not in state
    assert state["recheck_calls_by_specialty"] == {"radiology": 1, "pulmonology": 1}
    shared = state["shared_state"]
    assert shared.initial_opinions["pulmonology"].clinical_summary != shared.latest_opinions["pulmonology"].clinical_summary
    assert shared.latest_opinions["pulmonology"].clinical_summary == "调整后的署名"
    assert "CT3" in shared_facts(shared)
    assert len(shared.arbitration_rounds[0].responses) == 3
    with pytest.raises(ValueError, match="已有答复"):
        run([first], roles, state=state, version=2, history=[one, two], session=session)


def test_existing_answer_is_forwarded_once_and_stronger_conditions_reopen():
    state = make_state()
    request = task(owner="radiology", question="请核实网格")

    def radiology(messages, info):
        return _reply(dict(responses=[dict(query_id="v1.1", target_specialty="radiology", status="confirmed",
                                           answer="网格存在", supporting_fact_ids=["CT1"])]))

    def clinical(messages, info):
        assert "网格存在" in _prompt(messages)
        return _reply(dict(responses=[dict(query_id="v1.1.rheumatology", target_specialty="rheumatology",
                                           status="not_recorded", answer="本科无补充实证")]))

    a, = run([request], dict(radiology=radiology), state=state)
    forwarded = request.model_copy(update={"reassess_by": ["rheumatology"]})
    b, = run([forwarded], dict(rheumatology=clinical), state=state, history=[a], version=2)
    assert b.reused_from == a.id and len(b.queries) == 1 and b.queries[0].target_specialty == "rheumatology"
    for changed in (dict(intent="verify_conflict"), dict(required_ct_view="呼气相"), dict(sources=["H2"])):
        validate_tasks([request.model_copy(update=changed)], shared=state["shared_state"], enabled=METHODS,
                       issue_ids=["i1"], history=[a, b])
    with pytest.raises(ValueError, match="已有答复"):
        run([forwarded], {}, state=state, history=[a, b], version=3)


def test_material_provenance_and_nonexistent_citations_are_checked_after_recovery():
    state = make_state()
    request = task("hypothesize")
    attempts = []

    def chair(messages, info):
        attempts.append(len(messages))
        return _reply(dict(course="暂无新解释", proposals=[], sources=["H2"] if len(attempts) > 1 else ["S2"]))

    action, = run([request], {"chair": chair}, state=state)
    assert len(attempts) == 2
    for change in (dict(material_ids=["S1"]), dict(material_digest="改写材料"),
                   dict(analysis=action.analysis.model_copy(update={"sources": ["S2"]}))):
        with pytest.raises(ValueError):
            verify_batch([request], [action.model_copy(update=change)], shared=state["shared_state"], judgment=JUDGMENT,
                         history=[], version=1, views=state["case_views"], raw_ct=state["raw_ct_observations"])


@pytest.mark.parametrize("fresh", [False, True])
def test_explicit_names_cannot_reintroduce_a_withdrawn_only_candidate_or_formatted_copy(fresh):
    state = make_state()
    shared = state["shared_state"]
    # 一项复述和一项真正不同的所见来自另一观察，不可合并删除。
    rad = shared.latest_opinions["radiology"]
    row = rad.objective_findings[0]
    rad.objective_findings.append(row.model_copy(update={
        "dimension": "检查：", "finding": "网　格。", "supporting_fact_ids": ["CT2"],
    }))
    request = task("premise", independent=fresh, withdraw=["H1", "CT1"],
                   hypotheses=["方向甲", "方 向 乙", "方向丙", "未提供依据的解释"])
    received = []

    def chair(messages, info):
        data = json.loads(_prompt(messages))
        assert set(data["hypotheses"]) == {"方向乙", "方向丙"}
        assert "方向甲" not in str(data) and "H1" not in str(data)
        assert "网" not in str(data) and "索条" in str(data)
        received.append(data)
        return _reply(dict(ordering="暂不能排定", dependencies="受限", action_conditions="核实", sources=["H2"]))

    run([request], {"chair": chair}, state=state)
    assert len(received) == 1


def test_merged_calls_record_the_true_recipient_inputs_and_keep_individual_answers():
    state = make_state()
    before = deepcopy(state)
    checks = [
        task(id="a", owner="radiology", sources=["H1"], question="网格是否存在", reassess_by=["pulmonology"]),
        task(id="b", owner="radiology", sources=["H2"], question="索条是否存在", reassess_by=["pulmonology"]),
        task(id="c", owner="pulmonology", sources=["H2"], question="症状始于何时"),
    ]

    def rad(messages, info):
        data = _prompt(messages)
        assert "首次记载粉尘暴露" in data and "症状起于上年" in data
        return _reply(dict(responses=[
            dict(query_id=f"v1.{n}", target_specialty="radiology", status="confirmed", answer=text,
                 supporting_fact_ids=[f"CT{n}"]) for n, text in enumerate(["网格存在", "索条存在"], 1)
        ]))

    def clinical(messages, info):
        data = _prompt(messages)
        assert "网格存在" in data and "索条存在" in data
        assert data.index("v1.3") < data.index("v1.1.pulmonology") < data.index("v1.2.pulmonology")
        return _reply(dict(responses=[
            dict(query_id=qid, target_specialty="pulmonology", status="not_recorded", answer="未见其他记录")
            for qid in ("v1.3", "v1.1.pulmonology", "v1.2.pulmonology")
        ], updated_opinion=dict(clinical_summary="起病时间仍未明，影像核实有网格和索条。")))

    a, b, c = run(checks, {"radiology": rad, "pulmonology": clinical}, state=state)
    from mdd_orchestrator.metacognition import _board
    sent = _board(state["shared_state"], [a, b, c])["activities"]
    assert "网格和索条" in sent[0]["signed_changes"]["pulmonology"]["after"]["clinical_summary"]
    assert all(x["signed_changes"]["pulmonology"] == {"same_update_as": a.id} for x in sent[1:])
    assert [len(x["responses"]) for x in sent] == [2, 2, 1]
    assert [r.query_id for r in a.responses] == ["v1.1", "v1.1.pulmonology"]
    assert [r.query_id for r in b.responses] == ["v1.2", "v1.2.pulmonology"]
    assert set(c.recipient_inputs) == {"pulmonology"}
    actual = a.recipient_inputs["radiology"]
    assert b.recipient_inputs["radiology"] == actual
    assert actual.query_ids == ["v1.1", "v1.2"]
    assert set(actual.material_ids) == {"CT1", "CT2", "H1", "H2"}
    assert set(c.recipient_inputs["pulmonology"].material_ids) == {"H1", "H2", "S1", "S2", "R1", "CT1", "CT2"}
    assert c.recipient_inputs["pulmonology"].query_ids == ["v1.3", "v1.1.pulmonology", "v1.2.pulmonology"]
    for field in ("query_ids", "material_ids"):
        corrupted = a.model_copy(deep=True)
        getattr(corrupted.recipient_inputs["radiology"], field).pop()
        with pytest.raises(ValueError, match="核查材料"):
            verify_batch(checks, [corrupted, b, c], version=1, shared=before["shared_state"],
                         history=[], judgment=JUDGMENT, raw_ct=before["raw_ct_observations"], views=before["case_views"])


def test_readback_rejects_unrelated_series_and_future_or_foreign_guidelines():
    from tests.factories import make_guideline_result
    from tools.ct_input import DicomSeriesInfo, SeriesParameters

    state = make_state()
    main = SeriesParameters(
        uid="1.2.3.9", number="9", manufacturer="GE", model="CT", plane="轴位",
        frames=400, thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0,
        spacing_mm=1.0, spacing_source="位置", kernel="LUNG", kernel_type="肺核",
        window_center=-600, window_width=1500, acquisition="吸气、仰卧",
    )
    secondary = main.model_copy(update={"uid": "1.2.3.10", "number": "10", "acquisition": "呼气、仰卧"})
    state["ct_series"] = DicomSeriesInfo(**state["ct_series"].model_dump(), parameters=main, alternatives=[secondary])
    state["raw_ct_observations"][0].series_ref = main.reference
    state["raw_ct_observations"][1].series_ref = secondary.reference
    state["retrieval_traces_by_role"] = {"radiology": [make_guideline_result("initial")]}
    state["shared_state"].latest_opinions["radiology"].objective_findings[0].cited_chunk_ids = ["initial"]
    before = deepcopy(state)
    checks = [
        task(id="a", owner="radiology", sources=["H1"], question="吸气相网格是否存在", required_ct_view="吸气相"),
        task(id="b", owner="radiology", sources=["H2"], question="俯卧位索条是否存在", required_ct_view="俯卧位"),
    ]

    def rad(messages, info):
        prompt = _prompt(messages)
        assert "首次记载粉尘暴露" in prompt and "症状起于上年" not in prompt and "v1.2" not in prompt
        return _reply(dict(responses=[dict(query_id="v1.1", target_specialty="radiology", status="confirmed",
                                           answer="网格存在", supporting_fact_ids=["CT1"], cited_chunk_ids=["initial"])]))

    active, missing = run(checks, {"radiology": rad}, state=state)
    assert missing.catalog_only and not missing.recipient_inputs and not missing.material_ids
    assert active.recipient_inputs["radiology"].query_ids == ["v1.1"]
    assert "H2" not in active.material_ids
    retrievals = {"radiology": [make_guideline_result("initial"), make_guideline_result("later")],
                  "rheumatology": [make_guideline_result("foreign")]}
    future = active.model_copy(update={"state_version": 2, "retrievals": {"radiology": [1]}})
    for field, value in [("supporting_fact_ids", ["CT2"]), ("cited_chunk_ids", ["later"]), ("cited_chunk_ids", ["foreign"])]:
        changed = active.model_copy(deep=True)
        setattr(changed.responses[0], field, value)
        with pytest.raises(ValueError, match="时相或体位|指南"):
            verify_batch(checks, [changed, missing], version=1, shared=before["shared_state"],
                         history=[], judgment=JUDGMENT, raw_ct=before["raw_ct_observations"], views=before["case_views"],
                         retrievals=retrievals, ct_series=before["ct_series"], all_activities=[active, missing, future])
