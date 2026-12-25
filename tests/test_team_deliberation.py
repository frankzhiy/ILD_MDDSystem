"""团队干预的反例、正向对照、分支复用、下游采纳与真实回执。"""

import json
from uuid import uuid4

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.mechanism_b import build_evidence_map, verify_attributions
from mdd_orchestrator.mechanism_c import (
    discussion_inputs,
    plan_revision,
    revision_queries,
    validate_plan,
    verify_updates,
)
from mdd_orchestrator.chair import reassessment_queries
from mdd_orchestrator.workflow import PRIVATE_CALLS, PairedRun, run_mdd_workflow
from schemas.deliberation import Attribution, Dependency, RevisionAudit, RevisionPlan
from schemas.mdd_state import (
    ArbitrationRoundRecord,
    DiagnosticConclusion,
    QueryResponse,
    SharedMDDState,
    TargetedQuery,
)
from schemas.specialist_opinion import DifferentialCandidate, SpecialistOpinion
from tests.test_mdd_orchestrator_workflow import (
    _ablation_models,
    _fake_scopes,
    _make_views,
    _role_configs,
    _StubRetriever,
    _StubCTSession,
    _specialist_model,
    _reading_args,
)


def board(status="limited_by_exam"):
    opinions = {
        role: SpecialistOpinion(
            case_id="03",
            specialty=role,
            clinical_summary="原署名",
            differential_diagnoses=[
                DifferentialCandidate(
                    diagnosis="病因大类",
                    support_strength="weak",
                    rationale="条件性意见",
                    supporting_fact_ids=["F1"],
                    opposing_fact_ids=["F2"],
                    against_or_limiting_points=["尚需核对来源"],
                )
            ],
        )
        for role in ("pulmonology", "rheumatology", "radiology")
    }
    q = TargetedQuery(
        query_id="q", target_specialty="radiology", question="是否可见该征象？", reassess_by=["pulmonology"]
    )
    r = QueryResponse(
        query_id="q",
        target_specialty="radiology",
        status=status,
        answer="核查原文",
        supporting_fact_ids=["CT1"] if status != "not_recorded" else [],
    )
    return SharedMDDState(
        case_id="03",
        has_hrct=True,
        active_specialties=list(opinions),
        initial_opinions=opinions,
        latest_opinions=opinions,
        pending_facts={"L3": "待回报"},
        arbitration_rounds=[ArbitrationRoundRecord(round_index=1, dispatched_queries=[q], responses=[r])],
    )


def dependency(**kw):
    data = dict(
        event="r1.q",
        claim="pulmonology.latest.1",
        effect="restrict",
        reason="可用性已变化",
        action="reassess",
        consequence="核实是否依赖不可用资料。",
    )
    return Dependency(**(data | kw))


def audit(s, *deps):
    events, claims = discussion_inputs(s)
    return RevisionAudit(
        events=events,
        claims=claims,
        plan=RevisionPlan(
            dependencies=list(deps),
            unchanged=sorted(set(events) - {d.event for d in deps}),
            stop_reason="核实后综合",
        ),
    )


def test_shared_sources_do_not_give_more_facts_or_erase_disagreement():
    s = board()
    b = build_evidence_map(s)
    assert set(b.by_fact) == {"F1", "F2", "CT1"}
    assert len(b.by_fact["F1"]) == 3
    assert b.statements["pulmonology.d1"].qualifications == ["尚需核对来源"]
    d = DiagnosticConclusion(
        diagnosis="主持人新推断",
        priority="primary",
        rationale="另有新依据",
        support_strength="moderate",
        supporting_fact_ids=["F1", "F1"],
        supporting_specialties=["pulmonology"],
    )
    a = Attribution(sources=["pulmonology.d1"], reservations=["r1.q"], interpretation="仅支持大类。")
    verify_attributions(b, [d], [a])
    assert d.supporting_fact_ids == ["F1"]
    assert b.statements[a.sources[0]].candidate != d.diagnosis
    for bad in (
        [],
        [a, a],
        [a.model_copy(update={"sources": ["rheumatology.d1"]})],
        [a.model_copy(update={"reservations": ["ghost"]})],
    ):
        with pytest.raises(ModelRetry):
            verify_attributions(b, [d], bad)
    for fact, source in (("F2", "pulmonology.d1"), ("CT1", "r1.q"), ("L3", "pulmonology.d1")):
        with pytest.raises(ModelRetry):
            verify_attributions(
                b,
                [d.model_copy(update={"supporting_fact_ids": [fact]})],
                [a.model_copy(update={"sources": [source]})],
            )


@pytest.mark.parametrize("status", ["confirmed", "excluded", "limited_by_exam", "not_recorded"])
def test_one_actual_reply_is_sent_once_per_owner_even_with_multiple_claims(status):
    s = board(status)
    x = audit(s, dependency(), dependency(claim="pulmonology.latest"))
    qs = revision_queries(s, x)
    assert len(qs) == 1
    body = json.loads(qs[0].objective_context)
    assert body["结论"] == status and body["答复"] == "核查原文"
    assert len(body["本科既有判断"]) == 2 and "可用性已变化" not in str(body)
    s.arbitration_rounds.append(
        ArbitrationRoundRecord(
            round_index=2,
            round_source="revision",
            dispatched_queries=qs,
            responses=[
                QueryResponse(
                    query_id=qs[0].query_id,
                    target_specialty="pulmonology",
                    status="limited_by_exam",
                    answer="仍受限",
                )
            ],
        )
    )
    b = build_evidence_map(s)
    assert b.by_answer["r1.q"] == ["r1.q", f"r2.{qs[0].query_id}"]
    y = audit(s, dependency())
    assert y.events["r1.q"].delivered == ["pulmonology"]
    with pytest.raises(ModelRetry):
        revision_queries(s, y)


def test_actual_delivery_does_not_depend_on_punctuation_or_query_id_prefix():
    s = board("confirmed")
    rnd = s.arbitration_rounds[0]
    q = reassessment_queries(rnd.dispatched_queries[0], rnd.responses[0], set())[0]
    rnd.dispatched_queries.append(q.model_copy(update={"query_id": "q_other"}))
    rnd.responses.append(
        QueryResponse(
            query_id="q_other",
            target_specialty="pulmonology",
            status="confirmed",
            answer="收到",
            supporting_fact_ids=["F1"],
        )
    )
    x = audit(s)
    assert x.events["r1.q"].eligible == ["rheumatology"]
    assert len(x.events) == 2
    assert revision_queries(s, x) == []
    rnd.responses.pop()
    with pytest.raises(ValueError, match="回执"):
        discussion_inputs(s)


def test_unknown_unrelated_and_external_only_cases():
    s = board()
    for d in (
        dependency(event="unknown"),
        dependency(claim="radiology.latest"),
        dependency(claim="unknown"),
        dependency(event="pending.L3"),
    ):
        with pytest.raises(ModelRetry):
            revision_queries(s, audit(s, d))
    x = audit(s, dependency(event="pending.L3", action="await"))
    assert revision_queries(s, x) == []
    with pytest.raises(ModelRetry):
        verify_updates(x, [])
    x.plan.unchanged = []
    with pytest.raises(ModelRetry):
        validate_plan(x.plan, x.events, x.claims)
    empty = plan_revision(SharedMDDState(case_id="03"))
    assert not empty.events and not empty.plan.dependencies and empty.plan.stop_reason


def answer(data):
    return ModelResponse(parts=[ToolCallPart("final_result", data)])


def prompt(messages):
    return next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")


@pytest.mark.parametrize("status", ["limited_by_exam", "not_recorded"])
@pytest.mark.parametrize("version", [7, 10, 11])
def test_new_information_is_reconsidered_before_merge_and_final_decision(tmp_path, status, version):
    process_review = version == 10
    models = _ablation_models()
    calls = []
    ordinary = models["chair"].function
    clinical = models["pulmonology"].function

    def rad(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" in props:
            return answer(
                {
                    "responses": [
                        dict(query_id="q", target_specialty="radiology", status=status, answer="条件不全。")
                    ]
                }
            )
        if "pattern_synthesis" in props:
            return answer(_reading_args(fact_ids=["CT1"]))
        return _specialist_model("radiology").function(messages, info)

    def pulm(messages, info):
        if "updated_opinion" not in info.output_tools[0].parameters_json_schema["properties"]:
            return clinical(messages, info)
        calls.append("pulm")
        body = json.loads(prompt(messages).split("targeted_queries:\n")[-1])[0]
        assert ("单项把握" in body["question"]) == process_review
        context = json.loads(body["objective_context"])
        assert context["结论"] == status and context["依据"] == []
        assert "可用性已变化" not in prompt(messages)
        return answer(
            dict(
                responses=[
                    dict(
                        query_id=body["query_id"],
                        target_specialty="pulmonology",
                        status="limited_by_exam",
                        answer="只能保持初步意见。",
                    )
                ],
                updated_opinion={"clinical_summary": "<修订>按现有证据保留。"},
            )
        )

    def plan(messages, info):
        payload = json.loads(prompt(messages))
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "predictions" in props:
            assert version == 11 and "条件不全" not in str(payload)
            calls.append("forecast")
            expected = dict(strength="weaker", relation="stable", action="wait", path="limit", reason="可用性已变化")
            return answer(dict(predictions=[dict(query_id="q", binary=True, skip_reason=None, edges=[dict(
                claim="pulmonology.1", premise="能否对比", linked_facts=[], alternative=None, prior_relation="unstated",
                action="图像对比", confirmed=expected, excluded=expected, uncertain=expected,
            )])]))
        if "changes" in props:
            assert process_review and set(k.split(".")[1] for k in payload) == {"pulmonology"}
            assert "可用性已变化" not in str(payload)
            return answer(dict(changes=[dict(
                role="pulmonology", target="原先的形态依据是否可用", before="before.pulmonology",
                after="after.pulmonology", event="event.pulmonology.r2.1",
                prior_relation="unstated", later_relation="unstated", strength="stable",
                bearing="unclear", reasoning="没有可用材料",
            )], limits="只有局部回执"))
        if "disagreement" in props:
            assert process_review and all(k.startswith("current.") for k in payload)
            return answer(dict(disagreement=dict(
                question="形态判断", left="current.pulmonology", right="current.radiology",
                left_basis="临床判断", right_basis="形态限制",
            ), limits="资料有限"))
        if "claims" in props:
            return answer(_fake_scopes(payload))
        if "withdrawals" in props:
            assert set(payload) == {"options", "observations", "probes"}
            assert "<修订>" not in str(payload)
            calls.append("withdrawal")
            return answer(dict(withdrawals=[dict(
                review_id=next(iter(payload["probes"])), target="可否维持原判断", residual="unclear",
                grounds=[], implication="尚无决定性独立支持。",
            )], forecast=None, limits="<外部条件>"))
        if "checks" in props:
            calls.append("check")
            assert len(payload) == 1
            qid, item = next(iter(payload.items()))
            assert item["原答复"] == "条件不全。" and item["复议答复"] == "只能保持初步意见。"
            assert "可用性已变化" not in str(payload) and "claims" not in str(payload)
            return answer({"checks": [dict(
                query_id=qid, concern=dict(statement="只能保持", source="条件不全", reason="<待核对>"),
            )]})
        if version == 11:
            assert "r1.q" not in payload["events"]
            return answer(dict(dependencies=[], unchanged=list(payload["events"]), stop_reason="没有其他变化。"))
        calls.append("plan")
        assert payload["events"]["r1.q"]["status"] == status
        assert "case_id" not in payload and "evidence_map" not in payload
        return answer(
            {
                "dependencies": [dependency().model_dump()],
                "unchanged": sorted(set(payload["events"]) - {"r1.q"}),
                "stop_reason": "外部资料等待补充。",
            }
        )

    def chair(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "dispatched_queries" in props:
            return answer(
                dict(
                    dispatched_queries=[
                        dict(
                            query_id="q",
                            target_specialty="radiology",
                            question="有无可比图像？",
                            reassess_by=["pulmonology"],
                        )
                    ]
                )
            )
        data = json.loads(prompt(messages))
        out = ordinary(messages, info).parts[0].args
        if "position" in props:
            return answer(out)
        assert ("comparison" in props) == ("evidence_first" in data)
        assert ("propagation" in data) == (version == 11 and "revision" in data)
        points = data.get("process_points", {})
        assert ("B1" in points) == (process_review and "evidence_map" in data)
        assert ("C1" in points) == (process_review and "revision" in data)
        assert ("process_responses" in props) == bool(points)
        if points:
            assert "合并专用说明" not in str(data)
            out["process_responses"] = [
                dict(point=k, basis="终判独立核对" if "final_stage" in props else "合并专用说明",
                     consequence="不改变行动") for k in points
            ]
        defs = info.output_tools[0].parameters_json_schema.get("$defs", {})
        assert ("EvidenceSelection" in defs or "ScopeSelection" in defs) == ("evidence_map" in data)
        if "ScopeSelection" in defs:
            assert data["scopes"] and "merge_attributions" not in data
        elif "evidence_map" in data:
            fields = defs["EvidenceSelection"]["properties"]
            assert "pulmonology.d1" in fields["same_claim"]["items"]["enum"]
            assert "r1.q" not in fields["same_claim"]["items"]["enum"]
            assert "text" not in data["evidence_map"]["statements"]["pulmonology.d1"]
            assert data["latest_opinions"]["pulmonology"]["differential_diagnoses"][0]["rationale"]
            options = fields["links"]["items"]["enum"]
            assert "S1@pulmonology.d1" in options and "S1" not in options
            assert "r1.q" in fields["reservations"]["items"]["enum"]
            assert not any(key.endswith("@r1.q") for key in options)
        if "revision" in data:
            assert "updates" in props
            qid, issue = next(iter(data["revision"]["concerns"].items()))
            assert issue["statement"] == "只能保持"
            assert set(issue) == {"statement", "source"}
            assert "合并时的核对结果" not in str(data)
            out["resolutions"] = [dict(
                review_id=qid, finding="uncertain", overall="supported", action_effect="unchanged",
                impact="终判核对" if "final_stage" in props else "合并时的核对结果",
            )]
            assert "<修订>" in data["latest_opinions"]["pulmonology"]["clinical_summary"]
            out["updates"] = [
                dict(
                    event="r1.q",
                    claim="pulmonology.latest.1",
                    change="qualify",
                    reason="<局限>",
                    action="只保留初步意见。",
                    **({"shift": dict(strength="stable", relation="stable", action="wait")} if version == 11 else {}),
                )
            ]
            if "final_stage" in props:
                assert "merge" not in data["revision"]
                assert data["independent_review"]["limits"] == "<外部条件>"
                assert "working_diagnosis" not in data["merged_evidence"]
                out["no_fork_reason"] = "等待可比材料"
                assert "<局限>" not in str(data)
                assert "merged_evidence" in data
                out.update(
                    final_stage=2,
                    stage_rationale="限制影响判断。",
                    treatment_guidance=None,
                    recommended_workups=[
                        dict(
                            item="取得可比图像",
                            priority="targeted",
                            purpose="核实",
                            expected_impact="复评",
                            feasibility_note="调阅",
                        )
                    ],
                )
                out["conclusions"][0]["support_strength"] = "weak"
        else:
            assert "updates" not in props
            assert "<修订>" not in str(data)
        return answer(out)

    models.update(
        chair=FunctionModel(chair),
        independent=FunctionModel(plan),
        pulmonology=FunctionModel(pulm),
        radiology=FunctionModel(rad),
    )
    traces = {}
    pair_id = uuid4().hex
    orders = [("A+B+C", "A", "A+B", "A+C"), ("A+C", "A+B", "A", "A+B+C")]
    if version == 11:
        orders.append(("A", "A+B", "A+C", "A+B+C"))
    for order in orders:
        with PairedRun(pair_id) as pair:
            session = _StubCTSession()
            for arm in order:
                with checkpoint_calls(
                    tmp_path / "cache",
                    mode=arm,
                    private_labels=PRIVATE_CALLS,
                ):
                    trace, folder = run_mdd_workflow(
                        case_views=_make_views(),
                        max_rounds=1,
                        role_models=models,
                        ct_session=session,
                        paired=pair,
                        ablation_mode=arm,
                        process_review=process_review, legacy=version == 7,
                        role_configs=_role_configs(),
                        retriever=_StubRetriever(),
                        save_outputs=arm not in traces,
                        output_dir=tmp_path / "results",
                    )
                if arm in traces:
                    if version == 11 and "C" in arm:
                        assert trace.forecast_timing == ("masked_replay" if order[0] == "A" else "prospective")
                        assert trace.belief == traces[arm].belief
                    assert trace.metrics.new_llm_requests == 0
                    assert (
                        traces[arm].integration == trace.integration
                        and traces[arm].revision == trace.revision
                        and traces[arm].process_review == trace.process_review
                    )
                    continue
                traces[arm] = trace
                assert trace.protocol == f"deliberation-{version}"
                if version == 11:
                    assert bool(trace.consensus) == ("B" in arm)
                    assert bool(trace.belief) == ("C" in arm)
                    labels = [c.label for c in trace.metrics.llm_calls]
                    assert ("independent:anticipate:R1" in labels) == ("C" in arm)
                    if "C" in arm:
                        assert trace.forecast_timing == "prospective"
                        assert trace.revision.decision[0].deviations == ["strength"]
                        changed = trace.model_dump(mode="json")
                        changed["revision"]["merge"][0]["deviations"] = []
                        with pytest.raises(ValueError, match="偏离预期"):
                            type(trace).model_validate(changed)
                if process_review:
                    assert len(trace.process_review.merge) == len(trace.process_review.decision) == arm.count("+")
                    if arm == "A+B+C":
                        changed = trace.model_dump(mode="json")
                        changed["process_review"]["passages"]["before.pulmonology"]["text"] = "替换了原话"
                        with pytest.raises(ValueError, match="核查引文"):
                            type(trace).model_validate(changed)
                        changed = trace.model_dump(mode="json")
                        changed["process_review"]["dissent"] = None
                        changed["process_review"]["passages"] = {
                            k: p for k, p in changed["process_review"]["passages"].items()
                            if p["phase"] != "current"
                        }
                        with pytest.raises(ValueError, match="实际分组"):
                            type(trace).model_validate(changed)
                        with pytest.raises(ValueError, match="协议版本"):
                            type(trace).model_validate(trace.model_dump() | {"protocol": "deliberation-7"})
                assert (trace.decision.final_stage == 2) == ("C" in arm)
                assert ("<修订>" in trace.decision.narrative_report_md) == ("C" in arm)
                assert ("B" in arm) == bool(trace.integration)
                assert ("C" in arm) == bool(trace.revision)
                assert all("修订" not in op.clinical_summary for op in trace.discussion_opinions.values())
                assert len(trace.arbitration_rounds) == 1 + int("C" in arm)
                research = (folder / f"{folder.name}.html").read_text()
                clinical_html = (folder / "clinical.html").read_text()
                assert ("合并前核查与主持人回应" in research) == (process_review and arm != "A")
                assert "合并前核查与主持人回应" not in clinical_html
                assert "证据合并时保留的分歧" in research
                assert "证据合并时保留的分歧" not in clinical_html
                assert ("&lt;局限&gt;" in research) == ("C" in arm)
                assert ("&lt;待核对&gt;" in research) == ("C" in arm)
                assert "复议前提核对" not in clinical_html
                assert "<局限>" not in research and "判断更新与复议" not in clinical_html
                assert ("专科意见与证据归属" in research) == ("B" in arm)
                assert ("主持人判为同一命题" in research) == ("B" in arm)
                assert "主持人判为同一命题" not in clinical_html
                assert "专科意见与证据归属" not in clinical_html
    assert calls == ["forecast" if version == 11 else "plan", "pulm", "check", "withdrawal"]
    assert traces["A+C"].revision == traces["A+B+C"].revision


def test_counterevidence_needs_independent_support_and_reason():
    from schemas.deliberation import Reinterpretation

    b = build_evidence_map(board())
    use = Attribution(
        sources=["pulmonology.d1"],
        reservations=[],
        interpretation="另有独立依据。",
        reinterpretations=[
            Reinterpretation(source="rheumatology.d1", fact="F2", reason="另一病因特异性线索。")
        ],
    )
    d = DiagnosticConclusion(
        diagnosis="备选病因",
        priority="secondary",
        support_strength="weak",
        rationale="合成依据",
        supporting_fact_ids=["F1", "F2"],
        supporting_specialties=["pulmonology", "rheumatology"],
    )
    verify_attributions(b, [d], [use])
    for bad in [dict(diagnosis="病因大类"), dict(supporting_fact_ids=["F2"])]:
        with pytest.raises(ModelRetry):
            verify_attributions(b, [d.model_copy(update=bad)], [use])


def test_intermediate_claim_is_visible_only_during_revision():
    from mdd_orchestrator.chair import _serialize_opinions

    s = board()
    op = s.initial_opinions["pulmonology"]
    s.arbitration_rounds[0].opinion_updates["pulmonology"] = op.model_copy(
        update={"clinical_summary": "中途判断"}
    )
    s.arbitration_rounds.append(ArbitrationRoundRecord(round_index=2, opinion_updates={"pulmonology": op}))
    _, claims = discussion_inputs(s)
    assert claims["pulmonology.initial"] == claims["pulmonology.latest"]
    assert claims["pulmonology.round1"] == "中途判断"
    assert "中途判断" not in str(_serialize_opinions(s))


def test_one_selected_link_binds_one_fact_and_its_actual_source():
    from mdd_orchestrator.mechanism_b import SourcedDiagnosis, resolve_selection, supporting_links
    from schemas.deliberation import EvidenceSelection

    graph = build_evidence_map(board())
    available = supporting_links(graph)
    assert set(available) == {f"F1@{role}.d1" for role in ("pulmonology", "rheumatology", "radiology")}
    raw = SourcedDiagnosis(
        diagnosis="团队综合", priority="primary", rationale="依据已核实观察", support_strength="moderate",
        evidence=EvidenceSelection(
            proposition="本次判断", positions=[], same_claim=[],
            links=["F1@pulmonology.d1", "F1@radiology.d1", "F1@pulmonology.d1"],
            reservations=["r1.q"], interpretation="共同依据，只计一次",
        ),
    )
    conclusion, use = resolve_selection(graph, raw)
    assert conclusion.supporting_fact_ids == ["F1"]
    assert conclusion.supporting_specialties == ["pulmonology", "radiology"]
    assert use.links == ["F1@pulmonology.d1", "F1@radiology.d1"]
    for key in ("F1", "pulmonology.d1", "F2@radiology.d1", "CT1@r1.q", "L3@r1.q", "F1@pathology.d1"):
        raw.evidence.links = [key]
        with pytest.raises(ModelRetry):
            resolve_selection(graph, raw)
    with pytest.raises(ModelRetry):
        verify_attributions(graph, [conclusion], [use.model_copy(update={"links": use.links[:1]})])


def test_replay_only_exposes_pre_merge_retrievals():
    from mdd_orchestrator.replay_discussion import prior_retrievals
    from tests.factories import make_guideline_result

    prior = make_guideline_result("before")
    post = make_guideline_result("after")
    calls = [
        dict(label="chair:arbitration:R1", tool_calls=1),
        dict(label="chair:evidence_merge", tool_calls=0),
        dict(label="chair:evidence_gating", tool_calls=1),
    ]
    raw = dict(
        metrics={"llm_calls": calls, "active_specialties": ["pulmonology"]},
        arbitration_rounds=[{"round_index": 1}],
        retrieval_traces_by_role={"chair": [prior, post], "pulmonology": [prior]},
    )
    assert prior_retrievals(raw) == {"chair": [prior], "pulmonology": [prior]}
    assert raw["retrieval_traces_by_role"]["chair"] == [prior, post]
    calls[0]["tool_calls"] = 2
    with pytest.raises(ValueError, match="边界"):
        prior_retrievals(raw)
    calls.reverse()
    with pytest.raises(ValueError, match="时序"):
        prior_retrievals(raw)


def test_replay_preserves_prefix_and_does_not_reuse_old_decision(tmp_path):
    from hashlib import sha256
    from mdd_orchestrator.replay_discussion import prepare
    from tools.ct_input import DicomSeriesInfo, SeriesParameters

    session = _StubCTSession()
    session._series = DicomSeriesInfo(
        **session.series_info.model_dump(),
        parameters=SeriesParameters(
            uid="1.2.3.9", number="9", manufacturer="GE", model="CT", plane="轴位", frames=400,
            thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0, spacing_mm=1.0,
            spacing_source="位置", kernel="LUNG", kernel_type="肺核", window_center=-600,
            window_width=1500, acquisition="吸气、仰卧",
        ),
    )
    models = _ablation_models()
    models["radiology"] = _specialist_model("radiology")
    original, _ = run_mdd_workflow(
        case_views=_make_views(), ct_session=session, max_rounds=1, role_models=models,
        role_configs=_role_configs(), save_outputs=False, retriever=_StubRetriever(),
    )
    raw = original.model_dump(mode="json")
    marker = "SYNTHETIC-IDENTIFIER"
    for obj in [raw, raw["case_views"], *raw["initial_opinions"].values(), *raw["latest_opinions"].values(),
                raw["radiology_reading_initial"]["scan_info"], raw["radiology_reading_latest"]["scan_info"]]:
        obj["case_id"] = marker
    raw["decision"] = {"ablation_mode": "A", "stage_rationale": "不得重放的终判"}
    raw["merged_evidence"] = {"old": "不得重放的合并结果"}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(raw, ensure_ascii=False))
    digest = sha256(path.read_bytes()).hexdigest()
    with PairedRun(uuid4().hex) as pair:
        with pytest.raises(ValueError, match="变化"):
            prepare(pair, dict(path=path, sha256="bad"))
        views = prepare(pair, dict(path=path, sha256=digest))
        before, calls = pair.branches["discussion"]
        assert views.case_id == "replay" and marker not in str(before)
        assert before["shared_state"].base_anchors == views.radiology_view.base_anchors
        assert before["shared_state"].merged_evidence is None and not calls
        assert "不得重放" not in str(before)
        with pytest.raises(ValueError, match="已载入"):
            prepare(pair, dict(path=path, sha256=digest))
        replay, _ = run_mdd_workflow(
            case_views=views, paired=pair, ablation_mode="A+B", role_models=models,
            role_configs=_role_configs(), save_outputs=False, retriever=_StubRetriever(),
        )
        assert replay.replayed_from == digest
        assert replay.discussion_opinions == replay.latest_opinions
        assert replay.raw_ct_observations == original.raw_ct_observations
        assert [c.label for c in replay.metrics.llm_calls] == [
            "chair:evidence_first", "chair:evidence_merge", "independent:scope:pulmonology", "chair:evidence_gating", "reporter"
        ]
        assert "不得重放" not in replay.model_dump_json()


def test_claim_match_does_not_grant_a_vote_or_a_fact():
    from mdd_orchestrator.mechanism_b import SourcedDiagnosis, resolve_selection, evidence_index
    from schemas.deliberation import EvidenceSelection

    state = board("confirmed")
    graph = build_evidence_map(state)
    draft = SourcedDiagnosis(
        diagnosis="病因大类", priority="primary", rationale="主持人综合", support_strength="moderate",
        evidence=EvidenceSelection(
            proposition="本次判断", positions=[], same_claim=["pulmonology.d1"], links=["CT1@r1.q"], reservations=[], interpretation="临床候选，影像提供观察。",
        ),
    )
    conclusion, use = resolve_selection(graph, draft)
    assert conclusion.supporting_specialties == ["radiology"]
    assert use.same_claim == ["pulmonology.d1"]
    assert graph.statements["pulmonology.d1"].status == "weak"
    assert conclusion.support_strength == "moderate"
    for entries in (["r1.q"], ["unknown"], ["pulmonology.d1", "pulmonology.d1"]):
        draft.evidence.same_claim = entries
        with pytest.raises(ModelRetry, match="same_claim"):
            resolve_selection(graph, draft)
    draft.evidence.same_claim = []
    draft.diagnosis = "未被直接提出的病因"
    assert resolve_selection(graph, draft)[1].same_claim == []
    # 改变署名的主张，保留事实与级别。编号图不变，主持人仍必须能看到这一变化。
    old = evidence_index(graph)
    state.latest_opinions["pulmonology"].differential_diagnoses[0].diagnosis = "另一解释"
    changed = evidence_index(build_evidence_map(state))
    assert changed["by_fact"] == old["by_fact"]
    assert changed["statements"]["pulmonology.d1"]["candidate"] == "另一解释"
    assert changed["statements"]["pulmonology.d1"] != old["statements"]["pulmonology.d1"]


def test_reassessment_uses_exact_cited_records_in_the_recipient_view_only():
    from schemas.case_views import ClinicalFact
    s = board()
    views = _make_views()
    def fact(key, content, polarity="neutral"):
        return ClinicalFact(fact_id=key, content=content, polarity=polarity, source_field="test")
    views.pulmonology_view.clinical_facts = [
        fact("F1", "约 14 天"), fact("F2", "复查约 1 月"), fact("L3", "在途", "pending"),
        fact("F4", "虽可见但未引用"),
    ]
    views.rheumatology_view.clinical_facts = [fact("F5", "另一科的记录")]
    prior = s.latest_opinions["pulmonology"].model_copy(deep=True)
    prior.differential_diagnoses[0].supporting_fact_ids.extend(["F5", "L3"])
    s.initial_opinions["pulmonology"] = prior
    s.latest_opinions["pulmonology"].differential_diagnoses[0].supporting_fact_ids = ["F4"]
    x = audit(s, dependency(claim="pulmonology.initial.1"))
    (q,) = revision_queries(s, x, views=views)
    assert json.loads(q.objective_context)["本科所引病历原文"] == {"F1": "约 14 天", "F2": "复查约 1 月"}
    assert "另一科的记录" not in q.objective_context and "在途" not in q.objective_context
    assert "虽可见" not in q.objective_context and "可用性已变化" not in q.objective_context
    with pytest.raises(ValueError, match="病例"):
        revision_queries(s, x, views=views.model_copy(update={"case_id": "not-same"}))


def test_review_requires_verbatim_same_question_and_separate_disposition():
    from mdd_orchestrator.mechanism_c import check_premises, verify_checks, verify_resolutions
    from schemas.deliberation import PremiseCheck, PremiseConcern, PremiseResolution

    assert check_premises(board(), _make_views(), [], []) == []
    items = {
        "q1": {"原答复": "范围不明", "所引病历": {"F": "病程两周"}, "复议答复": "短于两周"},
        "q2": {"原答复": "阴性", "所引病历": {}, "复议答复": "暂无依据"},
    }
    concern = PremiseConcern(statement="短于两周", source="病程两周", reason="时长被缩短")
    a = PremiseCheck(query_id="q1", concern=concern)
    b = PremiseCheck(query_id="q2", concern=None)
    verify_checks(items, [a, b])
    for bad in (dict(source="阴性"), dict(statement="暂无依据"), dict(source="病程14天")):
        with pytest.raises(ModelRetry):
            verify_checks(items, [a.model_copy(update={"concern": concern.model_copy(update=bad)}), b])
    with pytest.raises(ModelRetry):
        verify_checks(items, [a, a])
    x = audit(board(), dependency())
    x.checks = [a, b]
    result = PremiseResolution(review_id="q1", finding="limited", impact="保留实际时长")
    verify_resolutions(x, [result])
    for bad in ([], [result, result], [result.model_copy(update={"review_id": "q2"})]):
        with pytest.raises(ModelRetry):
            verify_resolutions(x, bad)


def test_premise_check_distinguishes_shared_history_from_the_selected_candidate():
    from schemas.case_views import ClinicalFact
    from mdd_orchestrator.mechanism_c import premise_inputs

    s, views = board(), _make_views()
    def record(key, content):
        return ClinicalFact(fact_id=key, content=content, polarity="neutral", source_field="test")
    views.pulmonology_view.clinical_facts = [
        record("F1", "有发热"), record("F3", "主诉发热七日"), record("F4", "新引用"), record("F5", "不相关"),
        record("F6", "未出结果").model_copy(update={"polarity": "pending"}),
    ]
    views.rheumatology_view.clinical_facts = [record("F7", "别科记录")]
    op = s.latest_opinions["pulmonology"]
    op.differential_diagnoses.append(op.differential_diagnoses[0].model_copy(
        update={"diagnosis": "其他解释", "supporting_fact_ids": ["F3", "F6", "F7"]},
    ))
    (q,) = revision_queries(s, audit(s, dependency()), views=views)
    assert json.loads(q.objective_context)["本科所引病历原文"] == {"F1": "有发热"}
    r = QueryResponse(query_id=q.query_id, target_specialty="pulmonology", answer="七日", status="confirmed",
                      supporting_fact_ids=["F4"])
    item = premise_inputs(s, views, [q], [r])[q.query_id]
    assert item["所引病历"] == {"F1": "有发热", "F3": "主诉发热七日", "F4": "新引用"}
    assert item["本科此前摘要"] == op.clinical_summary
    with pytest.raises(ValueError, match="派发"):
        premise_inputs(s, views, [q], [r.model_copy(update={"target_specialty": "rheumatology"})])
    with pytest.raises(ValueError, match="原文"):
        premise_inputs(s, views, [q.model_copy(update={"objective_context": q.objective_context.replace("有发热", "篡改")})], [r])


@pytest.mark.parametrize("use_b", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_chair_only_receives_resolution_fields_for_present_concerns(use_b, final):
    from mdd_orchestrator.chair import _protocol
    from schemas.deliberation import PremiseCheck, PremiseConcern
    s = board()
    if use_b:
        s.evidence_map = build_evidence_map(s)
    s.revision = audit(s, dependency(action="integrate"))
    for checks in ([], [PremiseCheck(query_id="q", concern=None)]):
        s.revision.checks = checks
        draft, _, data = _protocol(s, final=final)
        assert "resolutions" not in draft.model_json_schema()["properties"]
        assert "concerns" not in data["revision"]
    s.revision.checks = [PremiseCheck(query_id="q", concern=PremiseConcern(
        statement="答复", source="原话", reason="待核实",
    ))]
    draft, _, data = _protocol(s, final=final)
    assert "resolutions" in draft.model_json_schema()["required"]
    assert set(data["revision"]["concerns"]) == {"q"}


def test_explicit_positions_are_tied_to_this_candidate_and_the_speaker():
    from mdd_orchestrator.mechanism_b import verify_positions
    from schemas.deliberation import StatedPosition

    s = board()
    s.latest_opinions["pulmonology"].clinical_summary = "病因大类仍是首选。"
    s.arbitration_rounds[0].responses[0].answer = "已将病因大类下调。"
    graph = build_evidence_map(s)
    preference = StatedPosition(candidate_id="pulmonology.d1", stance="preferred", quote="病因大类仍是首选")
    change = StatedPosition(candidate_id="radiology.d1", stance="lowered", quote="已将病因大类下调")
    use = Attribution(
        proposition="病因大类", same_claim=["pulmonology.d1", "radiology.d1"], sources=["radiology.d1"],
        positions=[preference, change], reservations=[], interpretation="首选与异议均保留。",
    )
    verify_positions(s, graph, use)
    for invalid in (
        [preference, preference],
        [change.model_copy(update={"candidate_id": "pulmonology.d1"})],
        [preference.model_copy(update={"candidate_id": "rheumatology.d1"})],
        [change.model_copy(update={"quote": "是否可见该征象"})],
        [change.model_copy(update={"quote": "由中降为弱"})],
    ):
        with pytest.raises(ModelRetry):
            verify_positions(s, graph, use.model_copy(update={"positions": invalid}))


def test_scoped_resolution_does_not_force_equal_judgments_or_automatic_deferral():
    from pydantic import ValidationError
    from schemas.deliberation import PremiseResolution, ScopedResolution

    legacy = dict(review_id="q1", finding="limited", impact="局部不足，独立证据支持原判断。")
    assert PremiseResolution(**legacy).overall is None
    with pytest.raises(ValidationError):
        ScopedResolution(**legacy)
    result = ScopedResolution(**legacy, overall="supported", action_effect="unchanged")
    assert result.overall == "supported" and result.finding == "limited"


def test_scope_reference_never_grants_a_cross_level_or_foreign_vote():
    from mdd_orchestrator.mechanism_b import AlignedDiagnosis, locate_claims, resolve_scopes, speaker_record
    from schemas.deliberation import SignedClaims

    state = board()
    record = speaker_record(state, "radiology")
    assert "核查原文" in record["passages"].values()
    assert "是否可见" not in str(record) and "pulmonology" not in str(record)
    state.latest_opinions["pulmonology"].clinical_summary = "当前首选具体病因。"
    scopes = {}
    for role, level in (("radiology", "family"), ("pulmonology", "cause")):
        rec = speaker_record(state, role)
        claims = SignedClaims(claims=[dict(candidate_id=role+".d1", level=level, target="候选",
                                           stance="preferred" if level == "cause" else "mentioned", passage="summary:1")])
        scopes[role] = locate_claims(rec, claims)[0]
        claims.claims[0].passage = "rheumatology.d1:1"
        with pytest.raises(ModelRetry):
            locate_claims(rec, claims)
    draft = AlignedDiagnosis(
        diagnosis="具体病因", priority="primary", support_strength="moderate", rationale="仅一科倾向。",
        evidence=dict(scope_ids=["pulmonology"], proposition="具体病因", links=["F1@radiology.d1"],
                      reservations=[], interpretation="影像科只提供依据。"),
    )
    graph = build_evidence_map(state)
    diagnosis, use = resolve_scopes(graph, draft, scopes)
    assert diagnosis.supporting_specialties == ["radiology"]
    assert use.same_claim == ["pulmonology.d1"] and use.positions[0].quote == "当前首选具体病因。"
    for ids in (["radiology", "pulmonology"], ["other"], ["radiology", "radiology"]):
        draft.evidence.scope_ids = ids
        with pytest.raises(ModelRetry):
            resolve_scopes(graph, draft, scopes)
    draft.evidence.scope_ids = []
    assert resolve_scopes(graph, draft, scopes)[1].same_claim == []


def test_withdrawal_excludes_prior_vote_pending_and_restated_source():
    from mdd_orchestrator.mechanism_c import independent_material, verify_fresh_review
    from schemas.deliberation import FreshReview, PremiseCheck, PremiseConcern

    s = board()
    s.revision = audit(s, dependency())
    s.revision.checks = [PremiseCheck(query_id="q", concern=PremiseConcern(
        statement="当日新增", source="本次可见", reason="未获旧片",
    ))]
    data = independent_material(s, {"F1": "报告称本次可见", "F2": "另有配对比较", "L3": "未回报项目"})
    assert all(t not in str(data) for t in ("原署名", "未获旧片", "未回报项目", "可用性已变化"))
    review = FreshReview(withdrawals=[dict(review_id="q", target="是否新增", residual="sufficient",
                                           grounds=["record.F2"], implication="有独立比较")],
                         forecast=None, limits="不新增安排")
    verify_fresh_review(data, review)
    for wrong in ([], ["record.F1"], ["record.L3"], ["unknown"]):
        review.withdrawals[0].grounds = wrong
        with pytest.raises(ModelRetry):
            verify_fresh_review(data, review)
    review.withdrawals = []
    with pytest.raises(ModelRetry):
        verify_fresh_review(data, review)


def test_fork_flows_to_actual_workup_with_limits_or_can_be_declined():
    from mdd_orchestrator.chair import RevisedDecision, _render_impacts

    item = dict(item="核实既有记录", purpose="核对两种解释", feasibility_note="可立即核对", priority="targeted")
    impact = dict(first=dict(condition="记录可信", consequence="增强甲的支持"),
                  alternative=dict(condition="记录被纠正", consequence="重开鉴别"), boundary="缺记录时不能排除乙")
    d = RevisedDecision(final_stage=2, updates=[], stage_rationale="待补资料。", no_fork_reason=None,
                        recommended_workups=[dict(**item, expected_impact=impact)])
    workups, audit = _render_impacts(d)
    assert workups[0].expected_impact == audit.branches[0].describe()
    assert "增强甲的支持" in workups[0].expected_impact and "不能排除乙" in workups[0].expected_impact
    d.recommended_workups[0].expected_impact.first.condition = "记录被纠正"
    with pytest.raises(ModelRetry):
        _render_impacts(d)
    d.recommended_workups[0].expected_impact = "只作安全核实。"
    with pytest.raises(ModelRetry):
        _render_impacts(d)
    d.no_fork_reason = "当前没有可分流的检查。"
    assert _render_impacts(d)[1].branches == [None]
