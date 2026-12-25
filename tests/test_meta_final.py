"""通过真实 Pydantic AI 工具和输入契约检验终判，全部资料与服务为合成替身。"""
from __future__ import annotations

import json
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from configs.llm_config import LLMParams
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.meta_final import render_clinical, run_meta_final
from mdd_orchestrator.meta_report import render_progress
from mdd_orchestrator.workflow import PairedRun
from schemas.case_views import BaseAnchors
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import ConflictRecord, DiagnosticConclusion, MergedEvidenceSummary, SharedMDDState
from schemas.metacognition import TeamState
from schemas.protocol import PROTOCOL
from schemas.specialist_opinion import GuidelineCitation, ObjectiveFinding, SpecialistOpinion
from tests.admission_fixtures import assessment
from tests.factories import make_guideline_result
from tests.meta_fixtures import models
from tests.test_metacognition import run, task


class _Retriever:
    def __init__(self):
        self.lookup = make_guideline_result("treatment")
        self.lookup.chunks[0].meta = self.lookup.chunks[0].meta.model_copy(
            update={"clinical_stages": ("治疗与干预",)})
        self.lookup.chunks[0].content = "合成治疗依据，供测试。"
        self.calls = []

    def retrieve(self, query, filt):
        self.calls.append((query, filt))
        return self.lookup


def _state(mode="full", stage=2):
    op = SpecialistOpinion(
        case_id="synthetic-only", specialty="pulmonology",
        clinical_summary="既往有暴露，起始时间未明。",
        objective_findings=[ObjectiveFinding(dimension="职业史", finding="有暴露", supporting_fact_ids=["P1"])],
    )
    diagnosis = DiagnosticConclusion(
        priority="primary" if stage != 1 else "secondary", diagnosis="职业相关肺病",
        rationale="既往有暴露。", supporting_fact_ids=["P1"],
        supporting_specialties=["pulmonology"],
    )
    shared = SharedMDDState(
        case_id=op.case_id, ablation_mode=mode, base_anchors=BaseAnchors(age="57岁", sex="男"),
        active_specialties=["pulmonology"], initial_opinions={op.specialty: op},
        latest_opinions={op.specialty: op}, source_facts={"P1": "有职业暴露记录", "P2": "未共享内容"},
        clinical_fact_ids={"P1"}, pending_facts={"L4": "培养结果待回报"}, merged_evidence=MergedEvidenceSummary(
            working_diagnosis=diagnosis if stage != 1 else None),
    )
    state = TeamState(
        version=1, activity_ids=[], focus=None, issues=[], reviewed_stage=stage,
        plan_if_stop="需结合暴露史及病程复核。", action_items=["核实职业史"],
        synthesis=shared.merged_evidence, ordered_diagnoses=[diagnosis], limits=["起始时间未明"],
        admission=assessment(diagnosis.diagnosis, "P1", pending=shared.pending_facts) if stage == 3 else None,
        update_reason="过程材料勿入终判", facts={"P1": "有职业暴露记录"}, source_groups={"P1": "P1"},
        source_ids=["P1", "pulmonology"],
    )
    return shared, state


def _draft():
    return dict(reopen=None, recommended_workups=[dict(
        item="核实职业史", priority="essential", purpose="核实时间",
        feasibility_note="病情允许时床旁追问", expected_impact="明确接触时间与症状先后",
    )])


def _run(shared, reviewed, respond, retriever=None, prior=()):
    return run_meta_final(
        shared, reviewed=reviewed, model=FunctionModel(respond),
        config=LLMParams(max_steps=6, max_retries=3), retriever=retriever or _Retriever(),
        prior_retrieval_traces=prior,
    )


def _answer(data):
    return ModelResponse(parts=[ToolCallPart("final_result", data)])


@pytest.mark.parametrize("mode", ["base", "feedback", "compare", "full"])
def test_reviewed_end_only_sees_current_clinical_record_and_sourced_guidelines(mode):
    shared, reviewed = _state(mode)
    shared.source_facts["P3"] = reviewed.facts["P3"] = "接触强度低"
    reviewed.source_groups["P3"] = "P3"
    reviewed.source_ids.append("P3")
    shared.latest_opinions["pulmonology"].objective_findings.append(
        ObjectiveFinding(dimension="职业史", finding="接触强度低", supporting_fact_ids=["P3"]))
    reviewed.opposing_fact_ids = {"职业相关肺病": ["P3"]}
    ref = make_guideline_result("open")
    shared.latest_opinions["pulmonology"].cited_guidelines = [
        GuidelineCitation(chunk_id="open", key_point="合成依据")
    ]
    private = make_guideline_result("hidden")
    private.chunks[0].content = "仅专科私有原文"
    seen = []

    def respond(messages, info):
        seen.append(1)
        actual = str(messages)
        for hidden in ("过程材料勿入终判", "仅专科私有原文", "未共享内容", "synthetic-only", "独立替代依据",
                       "独立监控", "预期答案", "ablation_mode"):
            assert hidden not in actual
        body = json.loads(next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)))
        assert body["source_facts"] == {"P1": "有职业暴露记录", "P3": "接触强度低"}
        assert body["pending_facts"] == shared.pending_facts
        assert body["guideline_passages"]["open"]["content"] == ref.chunks[0].content
        assert body["reviewed"]["reviewed_stage"] == 2
        assert body["reviewed"]["opposing_fact_ids"] == {"职业相关肺病": ["P3"]}
        schema = info.output_tools[0].parameters_json_schema
        assert set(schema["properties"]) == {"reopen", "treatment_guidance", "recommended_workups"}
        assert schema["$defs"]["RecommendedWorkup"]["properties"]["item"]["enum"] == ["核实职业史"]
        assert set(t.name for t in info.function_tools) == {"search_guidelines"}
        return _answer(_draft())

    result = _run(shared, reviewed, respond, prior=[ref, private])
    assert seen == [1] and result.decision.conclusions == reviewed.ordered_diagnoses
    assert result.decision.stage_rationale == reviewed.plan_if_stop


@pytest.mark.parametrize("fid", ["P2", "L4", "before:P1", "不存在"])
def test_no_unshared_pending_or_previous_counterevidence_in_final(fid):
    shared, reviewed = _state()
    reviewed.opposing_fact_ids = {"职业相关肺病": [fid]}
    reviewed.facts[fid] = "伪造的共享依据"
    with pytest.raises(ValueError, match="反证"):
        _run(shared, reviewed, lambda *_: pytest.fail("错误的反证不能进入终判"))


def test_counterevidence_for_a_direction_can_prompt_return_and_is_visible_on_research_page():
    observed = []

    def respond(result, data, messages, info):
        if "reviewed_stage" in result:
            result["ordered_diagnoses"] = [dict(
                diagnosis="病因方向<甲>", priority="secondary", rationale="该方向尚待核实。",
                supporting_fact_ids=["S1"], supporting_specialties=["pulmonology"],
            )]
            result["opposing_fact_ids"] = {"病因方向<甲>": ["R2"]}
            if observed:
                assert data["return_from_final"] == "请复核该方向的反证"
                result["limits"].append("反证仍不足以排除该病因")
        if "reopen" in result:
            assert data["reviewed"]["opposing_fact_ids"] == {"病因方向<甲>": ["R2"]}
            observed.append(data["reviewed"]["version"])
            if len(observed) == 1:
                return {"reopen": "请复核该方向的反证"}
            assert "反证仍不足以排除该病因" in data["reviewed"]["limits"]
        return result

    trace = run("full", respond)
    assert observed == [1, 2] and len(trace.metacognition.reopened) == 1
    report = render_progress(trace)
    assert report.count("病因方向&lt;甲&gt;") == 2
    assert report.count("<strong>反证</strong>　R2") == 2
    assert "病因方向<甲>" not in report and "R2" not in trace.decision.narrative_report_md


def _with_retrieval(mode, *, query_at):
    original = models()["chair"]
    reopened = False

    def respond(messages, info):
        nonlocal reopened
        fields = info.output_tools[0].parameters_json_schema["properties"]
        final = "reopen" in fields or "final_stage" in fields
        prior = "dispatched_queries" in fields or "reviewed_stage" in fields
        if final and len(messages) == 1:
            assert "chk-wf-01" not in str(messages)
        if (query_at == "prior" and prior or query_at == "reopen" and final and not reopened
                or query_at == "final" and final) and len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="核实病因标准", disease_domains=["通用ILD"],
            ))])
        if query_at == "reopen" and final and not reopened:
            reopened = True
            return _answer({"reopen": "核对诊断标准"})
        answer = original.function(messages, info)
        if query_at == "final" and final:
            assert "chk-wf-01" in str(messages)
            draft = answer.parts[0].args
            draft["recommended_workups"] = [
                dict(w, cited_guidelines=[dict(chunk_id="chk-wf-01", key_point="合成鉴别依据")])
                for w in draft["recommended_workups"]
            ]
        return answer

    return run(mode, overrides={"chair": FunctionModel(respond)})


@pytest.mark.parametrize("mode,at", [("usual", "prior"), ("full", "prior"), ("full", "reopen")])
def test_readback_rejects_private_previous_search_as_final_source(mode, at):
    trace = _with_retrieval(mode, query_at=at)
    assert trace.metacognition.final_retrieval_start == 1
    assert not trace.decision.cited_guideline_ids
    row = trace.model_dump(mode="json")
    decision = row["decision"]
    decision["recommended_workups"][0]["cited_guidelines"] = [
        dict(chunk_id="chk-wf-01", document_name="001_ATS_ERS_2022.pdf", key_point="未共享的原文")
    ]
    decision["cited_guideline_ids"] = ["chk-wf-01"]
    row["metrics"]["unique_guidelines_cited"] = 1
    decision["metrics"] = row["metrics"]
    with pytest.raises(ValueError, match="终判引用"):
        MDDTrace.model_validate(row)
    if mode == "usual":
        row["merged_evidence"]["working_diagnosis"] = dict(
            priority="primary", diagnosis="合成病因",
            rationale="试图把私有检索改写为已共享", supporting_fact_ids=["R2"],
            supporting_specialties=["rheumatology"],
            cited_guidelines=decision["recommended_workups"][0]["cited_guidelines"],
        )
        with pytest.raises(ValueError, match="常规合并引用"):
            MDDTrace.model_validate(row)
        row["merged_evidence"]["working_diagnosis"] = None
    row["metacognition"]["final_retrieval_start"] = 0
    with pytest.raises(ValueError, match="终判检索|仲裁检索"):
        MDDTrace.model_validate(row)
    if at == "reopen":
        row = trace.model_dump(mode="json")
        row["metacognition"]["reopened"][0]["retrieval_indices"] = [1]
        with pytest.raises(ValueError, match="终判退回检索"):
            MDDTrace.model_validate(row)


@pytest.mark.parametrize("mode", ["usual", "full"])
def test_final_own_search_is_permitted_and_requires_its_start_index(mode, tmp_path):
    with checkpoint_calls(tmp_path, mode=mode):
        trace = _with_retrieval(mode, query_at="final")
    assert trace.metacognition.final_retrieval_start == 0
    assert trace.decision.cited_guideline_ids == ["chk-wf-01"]
    MDDTrace.model_validate_json(trace.model_dump_json())
    with checkpoint_calls(tmp_path, mode=mode):
        restored = _with_retrieval(mode, query_at="final")
    assert restored.metrics.new_llm_requests == 0 and restored.metacognition == trace.metacognition
    assert restored.retrieval_traces_by_role == trace.retrieval_traces_by_role
    row = trace.model_dump(mode="json")
    row["metacognition"].pop("final_retrieval_start")
    with pytest.raises(ValueError, match="终判检索起点"):
        MDDTrace.model_validate(row)


def test_paired_first_synthesis_transfers_only_the_shared_citation():
    seen = []
    original = models()["chair"]

    def respond(messages, info):
        fields = info.output_tools[0].parameters_json_schema["properties"]
        if "reviewed_stage" in fields and len(messages) == 1:
            seen.append("search")
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="核实合成病因", disease_domains=["通用ILD"],
            ))])
        answer = original.function(messages, info)
        if "reviewed_stage" in fields:
            answer.parts[0].args["ordered_diagnoses"] = [dict(
                priority="secondary", diagnosis="合成病因",
                rationale="仍待鉴别。", supporting_fact_ids=["R2"], supporting_specialties=["rheumatology"],
                cited_guidelines=[dict(chunk_id="chk-wf-01", key_point="合成诊断依据")],
            )]
        if "reopen" in fields:
            assert "ATS/ERS ILD diagnosis" in str(messages)
            seen.append("final")
        return answer

    with PairedRun(uuid4().hex) as pair:
        for mode in ("base", "full"):
            trace = run(mode, overrides={"chair": FunctionModel(respond)}, paired=pair)
            assert trace.metacognition.final_retrieval_start == 1
            assert trace.decision.cited_guideline_ids == ["chk-wf-01"]
            MDDTrace.model_validate_json(trace.model_dump_json())
    assert seen == ["search", "final", "final"]


def test_chair_action_cannot_backfill_its_retrieval_from_final():
    def hook(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            result.update(selected=[task(method="clarify", owner="chair")], stop_reason="")
        if "reviewed_stage" in result and data["version"] == 2:
            result["uptake"] = [dict(activity_id="v1.1", issue_id="I1", effect="仍需核实暴露起点")]
        return result

    original = models(hook)["chair"]

    def respond(messages, info):
        fields = info.output_tools[0].parameters_json_schema["properties"]
        if len(messages) == 1 and ("scope" in fields or "reopen" in fields):
            assert "chk-wf-01" not in str(messages)
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="核实合成标准", disease_domains=["通用ILD"],
            ))])
        if "scope" in fields:
            return _answer(dict(scope="暴露史", interpretation="只有首次记载",
                                disagreement="起点待核", sources=["S1"]))
        return original.function(messages, info)

    trace = run("base", overrides={"chair": FunctionModel(respond)})
    assert len(trace.retrieval_traces_by_role["chair"]) == 2
    assert trace.metacognition.final_retrieval_start == 1
    row = trace.model_dump(mode="json")
    row["metacognition"]["activities"][0]["retrievals"]["chair"] = [1]
    with pytest.raises(ValueError, match="主持人行动检索"):
        MDDTrace.model_validate(row)


def test_attempted_overwrite_and_changed_arrangement_are_not_published():
    shared, reviewed = _state()
    seen = []

    def respond(messages, info):
        seen.append(1)
        if len(seen) == 1:
            return _answer(dict(_draft(), final_stage=3, conclusions=[]))
        if len(seen) == 2:
            row = _draft()
            row["recommended_workups"][0]["item"] = "擅自新增检查"
            return _answer(row)
        return _answer({"reopen": "暴露先后未能核实，主诊断及下一步安排均须重审。"})

    result = _run(shared, reviewed, respond)
    assert len(seen) == 3 and result.decision is None and "暴露先后" in result.reopen


def test_usual_can_withdraw_primary_with_no_replacement_without_assigning_specific_stage():
    shared, _ = _state("usual")

    def respond(messages, info):
        assert "独立替代依据" not in str(messages) and "reopen" not in str(messages)
        args = _draft()
        args.pop("reopen")
        return _answer(dict(args, final_stage=1, stage_rationale="无法确认病因。", conclusions=[]))

    result = _run(shared, None, respond)
    assert result.decision.final_stage == 1 and not result.decision.conclusions


def _therapy():
    return dict(
        medications=[dict(
            drug="合成药", scope="individualized", dose="模拟剂量", route="模拟途径", frequency="模拟频次",
            duration="复评", adjustment="暂缓", rationale="模拟理由", chunk_id="treatment", missing_inputs=[],
            safety_assessment="逐项核查结果", supporting_fact_ids=["P1"],
        )],
        core_strategy="模拟策略", pre_treatment_safety="评估安全性", supportive_and_comorbidity_care="支持措施",
        monitoring_and_followup="定期评估",
    )


@pytest.mark.parametrize("block", ["hold", "treatment_gap", "pending", "population", "stage", "unseen", "none"])
def test_safety_checks_prior_access_population_use_and_patient_sources(block):
    shared, reviewed = _state(stage=3)
    retriever = _Retriever()
    if block == "population":
        retriever.lookup.chunks[0].meta = retriever.lookup.chunks[0].meta.model_copy(update={"population": "儿科"})
    if block == "stage":
        retriever.lookup.chunks[0].meta = retriever.lookup.chunks[0].meta.model_copy(
            update={"clinical_stages": ("诊断与鉴别",)})
    if block == "hold":
        shared.merged_evidence.safety_holds = ["需复核安全前提"]
    if block == "treatment_gap":
        reviewed.admission.gaps[0].impact = "treatment"
    attempts = []

    def respond(messages, info):
        if not retriever.calls and block != "unseen":
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="合成治疗依据", disease_domains=["通用ILD"], clinical_stages=["治疗与干预"],
            ))])
        attempts.append(1)
        tx = _therapy()
        if block == "pending":
            tx["medications"][0]["supporting_fact_ids"] = ["L4"]
        if len(attempts) > 1:
            tx["medications"] = []
            tx["withholding_reason"] = "当前无可靠用药依据，复核后再评估。"
        return _answer(dict(_draft(), treatment_guidance=tx))

    result = _run(shared, reviewed, respond, retriever, prior=[retriever.lookup] if block == "unseen" else [])
    assert len(retriever.calls) == len(result.retrieval_trace) == (0 if block == "unseen" else 1)
    if retriever.calls:
        assert retriever.calls[0][1].allow_treatment_stages
    tx = result.decision.treatment_guidance
    assert result.decision.final_stage == 3
    if block == "none":
        assert len(attempts) == 1 and tx.medications
        assert tx.cited_guidelines[0].chunk_id == "treatment"
    else:
        assert len(attempts) == 2 and tx.withholding_reason and not tx.medications
        if block == "hold":
            assert "需复核安全前提" in tx.pre_treatment_safety
        if block == "treatment_gap":
            assert "培养结果待回报" in tx.pre_treatment_safety


def test_usual_blocks_unresolved_core_even_with_an_anchored_primary():
    shared, state = _state("usual")
    shared.conflicts = [ConflictRecord(
        conflict_id="d", topic="时间关系", summary="发病先后未能核实", is_core=True, resolved=False)]
    attempts = []

    def respond(messages, info):
        attempts.append(1)
        args = _draft()
        args.pop("reopen")
        args.update(final_stage=2, stage_rationale="时间未明", conclusions=[state.ordered_diagnoses[0].model_dump()])
        if len(attempts) == 1:
            tx = _therapy()
            tx.update(medications=[], withholding_reason="暂不列药。")
            args.update(final_stage=3, treatment_guidance=tx, admission=assessment(
                "职业相关肺病", "P1", pending=shared.pending_facts).model_dump())
        return _answer(args)

    result = _run(shared, None, respond)
    assert len(attempts) == 2 and result.decision.final_stage == 2


def test_clinical_minutes_only_express_signed_judgments_and_real_arrangements():
    shared, reviewed = _state(stage=1)
    draft = _run(shared, reviewed, lambda messages, info: _answer(_draft())).decision
    decision = MDDDecision(
        case_id=shared.case_id, ablation_mode=shared.ablation_mode, protocol=PROTOCOL,
        narrative_report_md="", **draft.model_dump(),
    )
    md = render_clinical(decision, shared.latest_opinions)
    assert "病因尚未明确" in md and "待鉴别职业相关肺病" in md and "工作诊断" not in md
    assert "既往有暴露，起始时间未明。" in md
    assert "病情允许时床旁追问" in md and md.count("核实职业史") == 1
    for hidden in ("Stage", "独立监控", "消融组", "过程材料", "治疗与随访", PROTOCOL):
        assert hidden not in md
    decision.recommended_workups[0].feasibility_note = "按独立监控反馈处理"
    with pytest.raises(ValueError, match="研究流程"):
        render_clinical(decision, shared.latest_opinions)
    decision.recommended_workups[0].feasibility_note = "合成药100mg每日一次"
    with pytest.raises(ValueError, match="给药安排"):
        render_clinical(decision, shared.latest_opinions)


def test_reopened_version_and_five_artifacts_have_matching_provenance(tmp_path):
    from mdd_orchestrator.reporter import read_published_trace
    from mdd_orchestrator.workflow import run_mdd_workflow
    from tests.test_mdd_orchestrator_workflow import _make_views, _role_configs, _StubRetriever

    final_versions = []

    def hook(result, data, messages, info):
        if "reopen" in result:
            final_versions.append(data["reviewed"]["version"])
            if len(final_versions) == 1:
                return dict(reopen="临床取舍需要重审，发现新的限制。")
        if "findings" in result:
            result["goal_check"] = "审核专属<script>标记</script>"
            result["findings"][0]["needs_response"] = True
        if "selected" in result:
            result["responses"] = [
                dict(finding_id="F1", disposition="partial", rationale="未能确认起点",
                     sources=["S1"], residual_risk="时间关系仍不清楚", requires_revision=False)
            ]
        if "reviewed_stage" in result and data["version"] == 2:
            assert data["return_from_final"].startswith("临床取舍需要重审")
            result["limits"].append("新确认的限制")
        return result

    trace, output = run_mdd_workflow(
        case_views=_make_views(has_hrct=False), protocol=PROTOCOL, ablation_mode="full",
        output_dir=tmp_path, role_models=models(hook), role_configs=_role_configs(), retriever=_StubRetriever(),
    )
    assert final_versions == [1, 2]
    assert not list(tmp_path.rglob(".staging-*"))
    assert len(list(output.iterdir())) == 5
    saved = read_published_trace(output, trace.case_id, "full")
    assert saved.decision == trace.decision
    research = (output / (output.name + ".html")).read_text()
    clinical = (output / "clinical.html").read_text()
    for term in (PROTOCOL, "独立监控", "行动后果比较", "终判退回综合", "第 2 版", "审核专属",
                 "临床取舍需要重审", "部分采纳", "模型调用、复用及重试"):
        assert term in research and term not in clinical and term not in trace.decision.narrative_report_md
    assert "审核专属&lt;script&gt;标记" in research
    assert "病因尚未明确" in clinical and "复核暴露史" in clinical
    for key, replacement in (("narrative_report_md", "额外诊断"), ("stage_rationale", "篡改理由")):
        changed = trace.model_dump(mode="json")
        changed["decision"][key] = replacement
        with pytest.raises(ValueError):
            MDDTrace.model_validate(changed)
    for artifact in output.iterdir():
        raw = artifact.read_bytes()
        artifact.write_bytes(raw + b"tampered")
        with pytest.raises(ValueError):
            read_published_trace(output, trace.case_id, "full")
        artifact.write_bytes(raw)


def test_secondary_only_stage_two_remains_open_and_reports_unresolved_impact():
    shared, reviewed = _state(stage=2)
    reviewed.ordered_diagnoses[0].priority = "secondary"
    conflict = ConflictRecord(
        conflict_id="d", topic="接触与症状的先后", summary="暴露起始不详",
        current_impact="暂不能将肺部病变归因于暴露。", is_core=True, resolved=False,
    )
    shared.conflicts = [conflict]
    shared.merged_evidence.updated_conflicts = [conflict]
    draft = _run(shared, reviewed, lambda messages, info: _answer(_draft())).decision
    decision = MDDDecision(
        case_id=shared.case_id, ablation_mode=shared.ablation_mode, protocol=PROTOCOL,
        narrative_report_md="", unresolved_conflicts=[conflict], **draft.model_dump(),
    )
    text = render_clinical(decision, shared.latest_opinions)
    assert "初步鉴别方向为职业相关肺病，尚无首选病因" in text
    assert "接触与症状的先后" in text and conflict.current_impact in text
    assert "工作诊断为" not in text and "初步考虑" not in text


@pytest.mark.parametrize("field", ["workup", "therapy", "source"])
def test_dosing_outside_medication_and_empty_retrieval_are_rejected(field):
    shared, reviewed = _state(stage=3)
    retriever = _Retriever()
    attempts = []
    if field == "source":
        retriever.lookup.chunks[0].content = " "

    def respond(messages, info):
        if not retriever.calls:
            return ModelResponse(parts=[ToolCallPart("search_guidelines", dict(
                query="合成治疗依据", disease_domains=["通用ILD"], clinical_stages=["治疗与干预"],
            ))])
        attempts.append(1)
        args = dict(_draft(), treatment_guidance=_therapy())
        if len(attempts) > 1:
            args["treatment_guidance"].update(medications=[], withholding_reason="缺少依据，待复核后评估。")
        elif field == "therapy":
            args["treatment_guidance"]["core_strategy"] = "合成药 15 mg 每日一次"
        elif field == "workup":
            args["recommended_workups"][0]["purpose"] = "拟开始给药 15 mg/d"
        return _answer(args)

    result = _run(shared, reviewed, respond, retriever)
    assert len(attempts) == 2 and not result.decision.treatment_guidance.medications

def test_usual_rechecks_patient_sex_before_rendering():
    shared, _ = _state("usual")
    attempts = []

    def respond(messages, info):
        attempts.append(1)
        workup = _draft()["recommended_workups"][0]
        if len(attempts) == 1:
            workup["feasibility_note"] = "患者为女性，可配合问诊。"
        return _answer(dict(final_stage=1, stage_rationale="病因未定。", conclusions=[],
                            recommended_workups=[workup]))

    result = _run(shared, None, respond)
    assert len(attempts) == 2
    assert result.decision.recommended_workups[0].feasibility_note == "病情允许时床旁追问"
