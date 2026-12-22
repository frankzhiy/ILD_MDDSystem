"""mdd_orchestrator/mechanism_c.py：尺子 1 解耦分桶、最坏情况翻转与三态锁死测试。"""

from __future__ import annotations

import json

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.mechanism_c import determine_locked_stage, run_mechanism_c_gating
from schemas.mdd_state import GlobalEvidenceGap, MergedEvidenceSummary, SharedMDDState
from schemas.specialist_opinion import DifferentialCandidate, ReasoningItem, SpecialistOpinion
from tools.ragflow.retrieve import RetrievalFilter, RetrievalResult


class _StubRetriever:
    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        del filt
        return RetrievalResult(query=query, chunks=[], applied_stage="strict", matched_document_count=0)


def _make_state_with_gaps(
    *,
    true_gaps: list[str],
    pending_gaps: list[str] = (),
    strength: str = "strong",
) -> SharedMDDState:
    return SharedMDDState(
        case_id="03",
        active_specialties=["pulmonology", "rheumatology"],
        has_hrct=False,
        latest_opinions={
            "pulmonology": SpecialistOpinion(
                case_id="03",
                specialty="pulmonology",
                clinical_summary="抗 PL-7 阳性抗合成酶综合征相关 ILD",
                reasoning_chain=[ReasoningItem(dimension="抗体", finding="抗 PL-7 强阳性", supporting_fact_ids=["P1"])],
                differential_diagnoses=[
                    DifferentialCandidate(
                        diagnosis="抗合成酶综合征相关ILD",
                        support_strength=strength,  # type: ignore[arg-type]
                        supporting_fact_ids=["P1"],
                        rationale="抗 PL-7 强阳性",
                    )
                ],
            ),
        },
        merged_evidence=MergedEvidenceSummary(
            true_gaps=[GlobalEvidenceGap(item=g, reason_needed="待补") for g in true_gaps],
            pending_gaps=[GlobalEvidenceGap(item=g, is_pending=True, reason_needed="在途") for g in pending_gaps],
        ),
    )


def test_determine_locked_stage_rules() -> None:
    assert determine_locked_stage(
        anchor_stable=False,
        has_moderate_or_strong_candidate=True,
        has_unresolved_core_conflict=False,
        minimal_flipping_set=[],
    )[0] == 1
    assert determine_locked_stage(
        anchor_stable=True,
        has_moderate_or_strong_candidate=False,
        has_unresolved_core_conflict=False,
        minimal_flipping_set=[],
    )[0] == 1
    assert determine_locked_stage(
        anchor_stable=True,
        has_moderate_or_strong_candidate=True,
        has_unresolved_core_conflict=True,
        minimal_flipping_set=[],
    )[0] == 2
    assert determine_locked_stage(
        anchor_stable=True,
        has_moderate_or_strong_candidate=True,
        has_unresolved_core_conflict=False,
        minimal_flipping_set=["抗Scl-70抗体"],
    )[0] == 2
    assert determine_locked_stage(
        anchor_stable=True,
        has_moderate_or_strong_candidate=True,
        has_unresolved_core_conflict=False,
        minimal_flipping_set=[],
    )[0] == 3


def test_mechanism_c_rule1_decouples_safety_and_unlocks_stage3() -> None:
    state = _make_state_with_gaps(
        true_gaps=["胸椎MRI肿瘤筛查", "稳定期肺功能"],
        pending_gaps=["痰病原学培养"],
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = json.dumps([str(m) for m in messages], ensure_ascii=False)
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "equivalent" in schema_props:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={"equivalent": False, "reason": "不同病因"},
                    )
                ]
            )
        if "raw_gaps" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": [
                                {
                                    "gap_id": "G1",
                                    "item": "痰病原学培养",
                                    "bucket": "treatment_safety",
                                    "source_items": ["痰病原学培养"],
                                    "is_pending": True,
                                    "rationale": "影响急性期是否上激素，不翻慢性主诊断",
                                },
                                {
                                    "gap_id": "G2",
                                    "item": "胸椎MRI肿瘤筛查",
                                    "bucket": "treatment_safety",
                                    "source_items": ["胸椎MRI肿瘤筛查"],
                                    "is_pending": False,
                                    "rationale": "影响用药安全与激素减量，不翻抗 PL-7 主诊断",
                                },
                                {
                                    "gap_id": "G3",
                                    "item": "稳定期肺功能",
                                    "bucket": "auxiliary",
                                    "source_items": ["稳定期肺功能"],
                                    "is_pending": False,
                                    "rationale": "严重度评估",
                                },
                            ]
                        },
                    )
                ]
            )
        if "gating_constraints" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 3,
                            "stage_rationale": "主诊断稳固，安全排查转交治疗阶段。",
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关ILD",
                                    "priority": "primary",
                                    "support_strength": "strong",
                                    "rationale": "抗 PL-7 支持",
                                    "supporting_fact_ids": ["P1"],
                                    "supporting_specialties": ["pulmonology"],
                                }
                            ],
                            "recommended_workups": [],
                            "treatment_guidance": {
                                "withholding_reason": "感染与胸椎病灶待排，暂缓启动激素并在回报后复评。",
                                "core_strategy": "先控制风险与完善安全基线。",
                                "pre_treatment_safety": "需完成痰病原学与胸椎肿瘤筛查。",
                                "supportive_and_comorbidity_care": "监测氧合。",
                                "monitoring_and_followup": "待急症排查回报后复评免疫抑制时机。",
                            },
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": None,
                        "primary_etiology": "抗合成酶综合征相关ILD",
                        "anchor_stable": True,
                        "rationale": "证据充分",
                    },
                )
            ]
        )

    res = run_mechanism_c_gating(
        state,
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=4),
        retriever=_StubRetriever(),
    )
    assert res.audit.locked_stage == 3
    assert res.audit.minimal_flipping_set == []
    assert set(res.audit.safety_handoff_gaps) == {"痰病原学培养", "胸椎MRI肿瘤筛查"}
    assert res.decision.final_stage == 3
    assert res.decision.treatment_guidance is not None


def test_mechanism_c_conjunctive_guard_catches_multi_gap_flip() -> None:
    state = _make_state_with_gaps(true_gaps=["抗Scl-70抗体", "禽鸟暴露史"])

    seen_gating_prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = json.dumps([str(m) for m in messages], ensure_ascii=False)
        if "gating_constraints" in text:
            seen_gating_prompts.append(text)
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "equivalent" in schema_props:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={"equivalent": False, "reason": "不同病因"},
                    )
                ]
            )
        if "raw_gaps" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": [
                                {
                                    "gap_id": "G1",
                                    "item": "抗Scl-70抗体",
                                    "bucket": "diagnostic",
                                    "source_items": ["抗Scl-70抗体"],
                                    "rationale": "核心抗体",
                                    "worst_case_hypothesis": "强阳性",
                                },
                                {
                                    "gap_id": "G2",
                                    "item": "禽鸟暴露史",
                                    "bucket": "diagnostic",
                                    "source_items": ["禽鸟暴露史"],
                                    "rationale": "关键暴露",
                                    "worst_case_hypothesis": "长期高暴露",
                                },
                            ]
                        },
                    )
                ]
            )
        if "联合最坏情况假设" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "imaging_pattern": None,
                            "primary_etiology": "系统性硬化症相关ILD",
                            "anchor_stable": True,
                            "rationale": "联合最坏情况下主病因翻转",
                        },
                    )
                ]
            )
        if "gating_constraints" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 2,
                            "stage_rationale": "联合最坏翻转锁定 Stage 2。",
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关ILD",
                                    "priority": "primary",
                                    "support_strength": "moderate",
                                    "rationale": "待核实",
                                    "supporting_fact_ids": ["P1"],
                                    "supporting_specialties": ["pulmonology"],
                                }
                            ],
                            "recommended_workups": [
                                {
                                    "item": "抗Scl-70抗体",
                                    "priority": "essential",
                                    "purpose": "鉴别病因",
                                    "expected_impact": "区分主病因",
                                    "feasibility_note": "静脉抽血可行",
                                }
                            ],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": None,
                        "primary_etiology": "抗合成酶综合征相关ILD",
                        "anchor_stable": True,
                        "rationale": "单项不足以翻转",
                    },
                )
            ]
        )

    res = run_mechanism_c_gating(
        state,
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=4),
        retriever=_StubRetriever(),
    )
    assert res.audit.joint_worst_case_checked is True
    assert res.audit.joint_worst_case_flipped is True
    assert res.audit.locked_stage == 2
    assert set(res.audit.minimal_flipping_set) == {"抗Scl-70抗体", "禽鸟暴露史"}
    assert res.decision.final_stage == 2
    assert seen_gating_prompts and "max_core_workups" in seen_gating_prompts[0]


def test_mechanism_c_partition_dedups_gap_id_and_clears_non_diagnostic_hypothesis() -> None:
    state = _make_state_with_gaps(true_gaps=["胸椎MRI", "稳定期肺功能"])
    captured_constraints: list[dict[str, object]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        text = json.dumps([str(m) for m in messages], ensure_ascii=False)
        if "raw_gaps" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "items": [
                                {
                                    "gap_id": "G1",
                                    "item": "胸椎MRI",
                                    "bucket": "treatment_safety",
                                    "source_items": ["胸椎MRI"],
                                    "rationale": "影响激素安全",
                                    "worst_case_hypothesis": "冗余最坏假设",
                                },
                                {
                                    "gap_id": "G1",
                                    "item": "稳定期肺功能",
                                    "bucket": "auxiliary",
                                    "source_items": ["稳定期肺功能"],
                                    "rationale": "严重度评估",
                                    "worst_case_hypothesis": "另一条冗余假设",
                                },
                            ]
                        },
                    )
                ]
            )
        if "gating_constraints" in text:
            captured_constraints.append({"seen": True})
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 3,
                            "stage_rationale": "主诊断稳固。",
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关ILD",
                                    "priority": "primary",
                                    "support_strength": "strong",
                                    "rationale": "抗 PL-7 支持",
                                    "supporting_fact_ids": ["P1"],
                                    "supporting_specialties": ["pulmonology"],
                                }
                            ],
                            "recommended_workups": [],
                            "treatment_guidance": {
                                "withholding_reason": "待完成安全排查。",
                                "core_strategy": "先完善安全基线。",
                                "pre_treatment_safety": "胸椎MRI。",
                                "supportive_and_comorbidity_care": "监测氧合。",
                                "monitoring_and_followup": "复评。",
                            },
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": None,
                        "primary_etiology": "抗合成酶综合征相关ILD",
                        "anchor_stable": True,
                        "rationale": "稳定",
                    },
                )
            ]
        )

    res = run_mechanism_c_gating(
        state,
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=4),
        retriever=_StubRetriever(),
    )
    assert len({g.gap_id for g in res.audit.partitioned_gaps}) == 2
    assert all(g.worst_case_hypothesis is None for g in res.audit.partitioned_gaps)
    assert captured_constraints


def test_mechanism_c_rejects_negating_existing_positives_and_separates_safety_workups() -> None:
    state = _make_state_with_gaps(true_gaps=["抗PL-7抗体方法学复核", "抗Scl-70抗体"])
    partition_attempts = 0
    gating_attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal partition_attempts, gating_attempts
        text = json.dumps([str(m) for m in messages], ensure_ascii=False)
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_props = final_tool.parameters_json_schema.get("properties", {})
        if "equivalent" in schema_props:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args={"equivalent": False, "reason": "不同病因"})]
            )
        if "raw_gaps" in text:
            partition_attempts += 1
            if partition_attempts == 1:
                items = [
                    {
                        "gap_id": "G1",
                        "item": "抗PL-7抗体方法学复核",
                        "bucket": "diagnostic",
                        "source_items": ["抗PL-7抗体方法学复核"],
                        "rationale": "质控",
                        "worst_case_hypothesis": "换方法学复核抗PL-7转阴，查体否定技工手",
                    },
                    {
                        "gap_id": "G2",
                        "item": "抗Scl-70抗体",
                        "bucket": "diagnostic",
                        "source_items": ["抗Scl-70抗体"],
                        "rationale": "未查抗体",
                        "worst_case_hypothesis": "强阳性",
                    },
                ]
            else:
                items = [
                    {
                        "gap_id": "G1",
                        "item": "抗PL-7抗体方法学复核",
                        "bucket": "auxiliary",
                        "source_items": ["抗PL-7抗体方法学复核"],
                        "rationale": "质控复核，不否定既有阳性事实",
                    },
                    {
                        "gap_id": "G2",
                        "item": "抗Scl-70抗体",
                        "bucket": "diagnostic",
                        "source_items": ["抗Scl-70抗体"],
                        "rationale": "未查抗体",
                        "worst_case_hypothesis": "强阳性",
                    },
                ]
            return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args={"items": items})])
        if "gating_constraints" in text:
            gating_attempts += 1
            if gating_attempts == 1:
                # 故意打包多项检查进一条超长标题，应被拦截重试
                workups = [
                    {
                        "item": "动脉血气；贫血病因化验；CRP与痰病原学",
                        "priority": "essential",
                        "category": "safety_baseline",
                        "purpose": "安全基线",
                        "expected_impact": "评估急症与安全",
                        "feasibility_note": "床旁可行",
                    }
                ]
            else:
                # diagnostic 核心检查 1 条（<= max_core_workups=2），另加 3 条独立 safety_baseline 检查不应计入诊断核心上限
                workups = [
                    {
                        "item": "抗Scl-70抗体",
                        "priority": "essential",
                        "category": "diagnostic",
                        "purpose": "鉴别重叠综合征",
                        "expected_impact": "确定病因归属",
                        "feasibility_note": "抽血可行",
                    },
                    {
                        "item": "静息动脉血气分析",
                        "priority": "essential",
                        "category": "safety_baseline",
                        "purpose": "评估低氧严重度",
                        "expected_impact": "保障安全",
                        "feasibility_note": "床旁采血可行",
                    },
                    {
                        "item": "贫血病因化验组合",
                        "priority": "essential",
                        "category": "safety_baseline",
                        "purpose": "排查重度贫血病因",
                        "expected_impact": "指导纠贫",
                        "feasibility_note": "抽血可行",
                    },
                    {
                        "item": "CRP与痰病原学",
                        "priority": "essential",
                        "category": "safety_baseline",
                        "purpose": "排除活动性感染",
                        "expected_impact": "明确感染状态",
                        "feasibility_note": "无创留痰可行",
                    },
                ]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 2,
                            "stage_rationale": "待核实抗Scl-70抗体。",
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关ILD",
                                    "priority": "primary",
                                    "support_strength": "strong",
                                    "rationale": "抗 PL-7 支持",
                                    "supporting_fact_ids": ["P1"],
                                    "supporting_specialties": ["pulmonology"],
                                }
                            ],
                            "recommended_workups": workups,
                        },
                    )
                ]
            )
        if "抗Scl-70抗体" in text and "inject_worst_case" in text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "imaging_pattern": None,
                            "primary_etiology": "系统性硬化病相关ILD",
                            "anchor_stable": True,
                            "rationale": "抗Scl-70强阳性翻转",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "imaging_pattern": None,
                        "primary_etiology": "抗合成酶综合征相关ILD",
                        "anchor_stable": True,
                        "rationale": "基线稳定",
                    },
                )
            ]
        )

    res = run_mechanism_c_gating(
        state,
        model=FunctionModel(respond),
        config=LLMParams(model="test-model", max_steps=6, max_retries=2),
        retriever=_StubRetriever(),
    )
    assert partition_attempts == 2
    assert gating_attempts == 2
    assert res.audit.locked_stage == 2
    assert res.audit.minimal_flipping_set == ["抗Scl-70抗体"]
    assert sum(1 for w in res.decision.recommended_workups if w.category == "safety_baseline") == 3


def test_mechanism_c_locks_stage2_on_mechanism_b_revision() -> None:
    stage, rationale = determine_locked_stage(
        anchor_stable=True,
        has_moderate_or_strong_candidate=True,
        has_unresolved_core_conflict=True,
        minimal_flipping_set=[],
        has_mechanism_b_revision=True,
    )
    assert stage == 2
    assert "机制 B" in rationale


def test_mechanism_c_allows_uncorroborated_single_method_positive_verification() -> None:
    from mdd_orchestrator.mechanism_c import _allows_uncorroborated_positive_verification
    from schemas.mdd_state import PartitionedGapItem

    item = PartitionedGapItem(
        gap_id="G1",
        item="抗PL-12抗体第二方法复核",
        bucket="diagnostic",
        source_items=["抗PL-12抗体第二方法复核"],
        rationale="单一方法学阳性且无肺外佐证",
        worst_case_hypothesis="第二方法复核转阴/假阳性",
    )
    assert _allows_uncorroborated_positive_verification(
        item,
        {"抗PL-12抗体第二方法复核": {"item": "抗PL-12抗体第二方法复核", "reason_needed": "单一方法学阳性缺乏肺外佐证"}},
        has_downgraded_clinical=False,
    ) is True

    corroborated_item = PartitionedGapItem(
        gap_id="G2",
        item="抗PL-7抗体复核",
        bucket="diagnostic",
        source_items=["抗PL-7抗体复核"],
        rationale="常规质控",
        worst_case_hypothesis="复核转阴",
    )
    assert _allows_uncorroborated_positive_verification(
        corroborated_item,
        {"抗PL-7抗体复核": {"item": "抗PL-7抗体复核", "reason_needed": "补录检测批号"}},
        has_downgraded_clinical=False,
    ) is False
