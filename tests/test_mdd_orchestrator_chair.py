"""mdd_orchestrator/chair.py：仲裁护栏、全局证据合并隔离与全领域 RAG 引用校验。"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from mdd_orchestrator.chair import (
    recheck_materials,
    run_chair_arbitration,
    run_evidence_merge,
)
from mdd_orchestrator.meta_final import run_meta_final
from schemas.case_views import BaseAnchors
from schemas.mdd_state import ConflictRecord, MergedEvidenceSummary, SharedMDDState
from schemas.radiology_reading import PatternCandidate
from schemas.specialist_opinion import DifferentialCandidate, GuidelineCitation, ObjectiveFinding, SpecialistOpinion
from tests.admission_fixtures import assessment
from tests.factories import make_guideline_result as _make_retrieval_result
from tools.ragflow.retrieve import (
    RetrievalFilter,
    RetrievalResult,
)


class _StubRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.calls: list[tuple[str, RetrievalFilter | None]] = []
        self._result = result

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        self.calls.append((query, filt))
        return self._result


def _sample_state(*, has_hrct: bool = True, with_fact_ids: bool = False) -> SharedMDDState:
    op_rad = SpecialistOpinion(
        case_id="case_03",
        specialty="radiology",
        clinical_summary="双肺胸膜下网格伴牵拉性支扩。" if has_hrct else "缺本次胸部 HRCT 影像。",
        objective_findings=(
            [
                ObjectiveFinding(
                    dimension="纤维化分布",
                    finding="双下肺胸膜下网格影",
                    supporting_fact_ids=["CT1"],
                )
            ]
            if with_fact_ids and has_hrct
            else []
        ),
    )
    op_pul = SpecialistOpinion(
        case_id="case_03",
        specialty="pulmonology",
        clinical_summary="慢性劳力性气促伴弥散减低。",
        objective_findings=(
            [
                ObjectiveFinding(
                    dimension="肺功能",
                    finding="DLCO 明显减低",
                    supporting_fact_ids=["P1"],
                )
            ]
            if with_fact_ids
            else []
        ),
    )
    op_rheu = SpecialistOpinion(
        case_id="case_03",
        specialty="rheumatology",
        clinical_summary="全套自身抗体阴性，无肺外 CTD 表现。",
        differential_diagnoses=(
            [
                DifferentialCandidate(
                    diagnosis="非 CTD 相关纤维化性 ILD",
                    supporting_fact_ids=["S1"],
                    rationale="抗体阴性",
                )
            ]
            if with_fact_ids
            else []
        ),
    )
    return SharedMDDState(
        case_id="case_03",
        ablation_mode="usual",
        base_anchors=BaseAnchors(age="65岁"),
        clinical_fact_ids={"P1", "S1"} if with_fact_ids else set(),
        source_facts={"P1": "DLCO 明显减低", "S1": "抗体阴性"} if with_fact_ids else {},
        max_rounds=2,
        current_round=0,
        active_specialties=["radiology", "pulmonology", "rheumatology"],
        has_hrct=has_hrct,
        initial_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
        latest_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
    )


def _share_guidelines(state: SharedMDDState, *results: RetrievalResult) -> None:
    state.latest_opinions["pulmonology"].cited_guidelines = [
        GuidelineCitation(chunk_id=chunk.chunk_id, document_name=chunk.document_name, key_point="合成引用")
        for result in results for chunk in result.chunks
    ]


def test_arbitration_blocks_inactive_pathology_and_missing_hrct_radiology() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            schema = info.output_tools[0].parameters_json_schema
            target = schema["$defs"]["TargetedQuery"]["properties"]["target_specialty"]
            assert set(target["enum"]) == {"pulmonology", "rheumatology"}
            # 试图派发给未参会的病理科
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "consensus_points": ["慢性进展性间质改变"],
                            "identified_conflicts": [],
                            "auto_resolved_queries": [],
                            "dispatched_queries": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": "pathology",
                                    "question": "请复核病理",
                                    "objective_context": "",
                                    "source_specialties": ["pulmonology"],
                                }
                            ],
                            "conflicts": [],
                            "chair_notes": "",
                        },
                    )
                ]
            )
        if attempts == 2:
            # 缺图态试图派发给影像科 Pass 2
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "consensus_points": ["缺图"],
                            "identified_conflicts": [],
                            "auto_resolved_queries": [],
                            "dispatched_queries": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": "radiology",
                                    "question": "请复核蜂窝肺",
                                    "objective_context": "",
                                    "source_specialties": ["pulmonology"],
                                }
                            ],
                            "conflicts": [],
                            "chair_notes": "",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "consensus_points": ["自身抗体阴性已由风湿科明确"],
                        "identified_conflicts": [],
                        "auto_resolved_queries": ["风湿抗体已明确阴性"],
                        "dispatched_queries": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "pulmonology",
                                "question": "请核查病历是否明确否认鸟类或霉菌暴露史。",
                                "objective_context": "",
                                "source_specialties": ["radiology"],
                            }
                        ],
                        "conflicts": [],
                        "chair_notes": "向呼吸科核实暴露史。",
                    },
                )
            ]
        )

    res = run_chair_arbitration(
        _sample_state(has_hrct=False),
        age="65岁",
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 3
    assert len(res.plan.dispatched_queries) == 1
    assert res.plan.dispatched_queries[0].target_specialty == "pulmonology"


def test_evidence_merge_only_reads_shared_board_not_raw_text() -> None:
    captured_prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    captured_prompts.append(part.content)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "established_phenotype": None,
                        "working_diagnosis": None,
                        "resolved_false_gaps": [
                            {
                                "original_specialty": "pulmonology",
                                "item": "自身抗体谱",
                                "resolved_by_specialty": "rheumatology",
                                "evidence_summary": "风湿科已确认全套自身抗体阴性",
                            }
                        ],
                        "true_gaps": [],
                        "confirmed_key_findings": ["全套自身抗体阴性"],
                    },
                )
            ]
        )

    merge_res = run_evidence_merge(
        _sample_state(has_hrct=True),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
    )
    assert len(merge_res.merged.resolved_false_gaps) == 1
    assert "raw_text" not in captured_prompts[0]
    assert "raw_ct_observation" not in captured_prompts[0]


def test_usual_final_all_domains_rag_and_citation_validation() -> None:
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={
            "merged_evidence": MergedEvidenceSummary(
                confirmed_key_findings=["全套自身抗体阴性", "胸膜下网格伴牵拉支扩"]
            )
        }
    )
    attempts = 0
    seen_schema: dict[str, Any] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        tool = next(t for t in info.function_tools if t.name == "search_guidelines")
        seen_schema.update(tool.parameters_json_schema)

        has_tool_return = any(
            isinstance(part, ToolReturnPart)
            for msg in messages
            for part in getattr(msg, "parts", [])
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={"query": "UIP IPF MDD", "disease_domains": ["通用ILD"]},
                    )
                ]
            )
        if attempts == 2:
            # 故意使用编造 chunk_id 触发 ModelRetry
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 2,
                            "stage_rationale": "尚缺明确暴露史及 BALF。",
                            "stage_cited_guidelines": [
                                {
                                    "chunk_id": "chk-fake",
                                    "document_name": "fake.pdf",
                                    "key_point": "假引用",
                                }
                            ],
                            "conclusions": [
                                {
                                    "diagnosis": "特发性肺纤维化",
                                    "priority": "primary",
                                    "rationale": "临床与影像方向相容。",
                                    "supporting_fact_ids": ["CT1"],
                                    "supporting_specialties": ["radiology", "pulmonology"],
                                    "limiting_points": ["暴露史未明"],
                                    "cited_guidelines": [],
                                }
                            ],
                            "recommended_workups": [
                                {
                                    "item": "追问暴露史及行 BALF 检查",
                                    "priority": "targeted",
                                    "purpose": "排除慢性过敏性肺炎",
                                    "expected_impact": "区分 IPF 与 fHP",
                                    "feasibility_note": "评估耐受后进行",
                                    "cited_guidelines": [],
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
                        "final_stage": 2,
                        "stage_rationale": "尚缺明确暴露史及 BALF。",
                        "stage_cited_guidelines": [
                            {
                                "chunk_id": "chk-chair-01",
                                "document_name": "001_ATS_ERS_ILD_2022.pdf",
                                "key_point": "MDD 需综合暴露排查确立 IPF 诊断。",
                            }
                        ],
                        "conclusions": [
                            {
                                "diagnosis": "特发性肺纤维化",
                                "priority": "primary",
                                "rationale": "临床与影像方向相容。",
                                "supporting_fact_ids": ["CT1"],
                                "supporting_specialties": ["radiology", "pulmonology"],
                                "limiting_points": ["暴露史未明"],
                                "cited_guidelines": [
                                    {
                                        "chunk_id": "chk-chair-01",
                                        "document_name": "001_ATS_ERS_ILD_2022.pdf",
                                        "key_point": "MDD 需综合暴露排查确立 IPF 诊断。",
                                    }
                                ],
                            }
                        ],
                        "recommended_workups": [
                            {
                                "item": "追问暴露史及行 BALF 检查",
                                "priority": "targeted",
                                "purpose": "排除慢性过敏性肺炎",
                                "expected_impact": "区分 IPF 与 fHP",
                                "feasibility_note": "评估耐受后进行",
                                "cited_guidelines": [],
                            }
                        ],
                    },
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-chair-01"))
    res = run_meta_final(
        state,
        reviewed=None,
        prior_retrieval_traces=[],
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )
    assert attempts == 3
    assert "风湿免疫相关ILD" in str(seen_schema)
    assert "治疗与干预" in str(seen_schema)
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].allow_treatment_stages is True
    assert res.decision.final_stage == 2
    assert res.decision.stage_cited_guidelines[0].chunk_id == "chk-chair-01"


@pytest.mark.parametrize("individualized", [True, False])
def test_usual_final_stage3_validates_treatment_guidance_citations(individualized: bool) -> None:
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={
            "source_facts": {"P1": "DLCO 明显减低"},
            "merged_evidence": MergedEvidenceSummary(
                confirmed_key_findings=["典型 UIP 影像", "自身抗体阴性", "无活动性感染"]
            )
        }
    )
    attempts = 0

    def _stage3_args(chunk_id: str) -> dict[str, Any]:
        return {
            "final_stage": 3,
            "admission": assessment("特发性肺纤维化", "CT1").model_dump(),
            "stage_rationale": "多学科证据支持明确 IPF 诊断，同步输出完整治疗方案。",
            "stage_cited_guidelines": [],
            "conclusions": [
                {
                    "diagnosis": "特发性肺纤维化",
                    "priority": "primary",
                    "rationale": "典型 UIP 影像且排除继发因素。",
                    "supporting_fact_ids": ["CT1"],
                    "supporting_specialties": ["radiology", "pulmonology"],
                    "limiting_points": [],
                    "cited_guidelines": [],
                }
            ],
            "recommended_workups": [],
            "treatment_guidance": {
                "medications": [dict(
                    drug="模拟药", scope="individualized" if individualized else "reference",
                    dose="5 mg", route="口服", frequency="每日一次",
                    duration="一周复评", adjustment="不耐受时暂停", rationale="核实安全基线后评估",
                    missing_inputs=[] if individualized else ["肝功能"], chunk_id=chunk_id,
                    safety_assessment="已核查相关基线与禁忌" if individualized else None,
                    supporting_fact_ids=(["CT1"] if attempts == 3 else ["P1"]) if individualized else [],
                    dose_excerpt="模拟药 5 mg",
                )],
                "core_strategy": "评估启动抗纤维化药物治疗策略。",
                "pre_treatment_safety": "核查肝肾功能及血常规基线，排除活动性感染。",
                "supportive_and_comorbidity_care": "按需氧疗评估及疫苗接种建议。",
                "monitoring_and_followup": "定期随访肝功能、胃肠道耐受性及肺功能趋势。",
                "cited_guidelines": [
                    {
                        "chunk_id": chunk_id,
                        "document_name": "001_ATS_ERS_ILD_2022.pdf",
                        "key_point": "IPF 建议评估抗纤维化治疗。",
                    }
                ],
            },
        }

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        has_tool_return = any(
            isinstance(part, ToolReturnPart)
            for msg in messages
            for part in getattr(msg, "parts", [])
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={
                            "query": "IPF antifibrotic treatment",
                            "disease_domains": ["纤维化性ILD与IPF/PPF"],
                            "clinical_stages": ["治疗与干预"],
                        },
                    )
                ]
            )
        if attempts == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_stage3_args("chk-fake-tx"))]
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=_stage3_args("chk-tx-01"))]
        )

    result = _make_retrieval_result("chk-tx-01")
    result.chunks[0].meta = result.chunks[0].meta.model_copy(update={"clinical_stages": ("治疗与干预",)})
    result.chunks[0].content = "模拟药 5 mg 每日一次"
    retriever = _StubRetriever(result)
    res = run_meta_final(
        state,
        reviewed=None,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6, max_retries=3),
        retriever=retriever,
    )
    assert attempts == (4 if individualized else 3)
    assert res.decision.final_stage == 3
    assert res.decision.treatment_guidance is not None
    assert res.decision.treatment_guidance.cited_guidelines[0].chunk_id == "chk-tx-01"


def test_arbitration_blocks_inactive_specialty_in_conflicts() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "consensus_points": ["纤维化特征"],
                            "identified_conflicts": ["病理形态不一致"],
                            "auto_resolved_queries": [],
                            "dispatched_queries": [],
                            "conflicts": [
                                {
                                    "conflict_id": "D1",
                                    "is_core": True,
                                    "topic": "组织学分型",
                                    "involved_specialties": ["pulmonology", "pathology"],
                                    "summary": "涉及未参会病理科",
                                    "resolved": False,
                                    "resolution_note": "",
                                }
                            ],
                            "chair_notes": "",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "consensus_points": ["纤维化特征"],
                        "identified_conflicts": [],
                        "auto_resolved_queries": [],
                        "dispatched_queries": [],
                        "conflicts": [],
                        "chair_notes": "已更正。",
                    },
                )
            ]
        )

    res = run_chair_arbitration(
        _sample_state(has_hrct=True),
        age="65岁",
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 2
    assert res.plan.conflicts == []


def test_evidence_merge_validates_specialties_and_preserves_prior_conflicts() -> None:
    prior_conflict = ConflictRecord(
        conflict_id="D1",
        is_core=True,
        topic="小叶中心结节是否存在",
        involved_specialties=["radiology", "pulmonology"],
        summary="初评未明确说明",
        resolved=False,
        resolution_note="",
    )
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(update={"conflicts": [prior_conflict]})
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # 试图塞入未参会病理科
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "established_phenotype": None,
                            "working_diagnosis": None,
                            "resolved_false_gaps": [],
                            "true_gaps": [
                                {
                                    "item": "肺活检",
                                    "source_specialties": ["pathology"],
                                    "is_pending": False,
                                    "reason_needed": "无效专科",
                                }
                            ],
                            "confirmed_key_findings": [],
                            "updated_conflicts": [prior_conflict.model_dump()],
                        },
                    )
                ]
            )
        if attempts == 2:
            # 试图删空已有分歧记录
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "established_phenotype": None,
                            "working_diagnosis": None,
                            "resolved_false_gaps": [],
                            "true_gaps": [],
                            "confirmed_key_findings": [],
                            "updated_conflicts": [],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "established_phenotype": None,
                        "working_diagnosis": None,
                        "resolved_false_gaps": [],
                        "true_gaps": [],
                        "confirmed_key_findings": ["已排除小叶中心结节"],
                        "updated_conflicts": [
                            {
                                "conflict_id": "D1",
                                "is_core": True,
                                "topic": "小叶中心结节是否存在",
                                "involved_specialties": ["radiology", "pulmonology"],
                                "summary": "影像 Pass 2 已排除",
                                "resolved": True,
                                "resolution_note": "CT2 未见小叶中心结节",
                            }
                        ],
                    },
                )
            ]
        )

    res = run_evidence_merge(
        state,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
    )
    assert attempts == 3
    assert len(res.merged.updated_conflicts) == 1
    assert res.merged.updated_conflicts[0].resolved is True


def test_usual_final_rejects_inactive_supporting_specialties_bad_facts_and_doc_mismatch() -> None:
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={
            "merged_evidence": MergedEvidenceSummary(
                confirmed_key_findings=["胸膜下网格", "DLCO 减低", "自身抗体阴性"]
            )
        }
    )
    prior_trace = [_make_retrieval_result("chk-chair-01")]
    _share_guidelines(state, *prior_trace)
    attempts = 0

    def _valid_args(
        *,
        specs: list[str] | None = None,
        fact_ids: list[str] | None = None,
        doc_name: str = "001_ATS_ERS_ILD_2022.pdf",
    ) -> dict[str, Any]:
        return {
            "final_stage": 2,
            "stage_rationale": "尚缺明确暴露史。",
            "stage_cited_guidelines": [
                {
                    "chunk_id": "chk-chair-01",
                    "document_name": doc_name,
                    "key_point": "MDD 综合评估。",
                }
            ],
            "conclusions": [
                {
                    "diagnosis": "纤维化性 ILD",
                    "priority": "primary",
                    "rationale": "影像网格影伴肺功能弥散下降。",
                    "supporting_fact_ids": ["CT1", "P1"] if fact_ids is None else fact_ids,
                    "supporting_specialties": ["radiology", "pulmonology"] if specs is None else specs,
                    "limiting_points": ["暴露史待明确"],
                    "cited_guidelines": [],
                }
            ],
            "recommended_workups": [
                {
                    "item": "追问暴露史",
                    "priority": "targeted",
                    "purpose": "明确过敏原暴露",
                    "expected_impact": "区分 fHP 与 IPF",
                    "feasibility_note": "评估耐受后进行",
                    "cited_guidelines": [],
                }
            ],
        }

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # 把未参会的病理科列为支持专科（硬打回）
            args = _valid_args(specs=["radiology", "pathology"])
        elif attempts == 2:
            # 引用未在共享板出现的事实编号（硬打回）
            args = _valid_args(fact_ids=["CT1", "H99"])
        elif attempts == 3:
            # 共享板有事实编号却留空 supporting_fact_ids（硬打回）
            args = _valid_args(fact_ids=[])
        else:
            # 指南 chunk_id 真实但 document_name 错配 -> 自动对齐权威文件名，不重试
            args = _valid_args(doc_name="wrong_doc.pdf")
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=args)])

    res = run_meta_final(
        state,
        reviewed=None,
        prior_retrieval_traces=prior_trace,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=8, max_retries=4),
        retriever=_StubRetriever(_make_retrieval_result("chk-chair-01")),
    )
    assert attempts == 4
    assert res.decision.stage_cited_guidelines[0].document_name == "001_ATS_ERS_ILD_2022.pdf"
    assert res.decision.conclusions[0].supporting_specialties == ["radiology", "pulmonology"]
    assert res.decision.conclusions[0].supporting_fact_ids == ["CT1", "P1"]


def test_arbitration_preserves_query_intent_consult_and_verify_conflict() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "consensus_points": ["存在间质性改变"],
                        "identified_conflicts": ["小叶中心结节存在跨科分歧"],
                        "auto_resolved_queries": [],
                        "dispatched_queries": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "intent": "consult",
                                "question": "初评记录中是否存在胸膜增厚？",
                                "objective_context": "",
                                "source_specialties": ["pulmonology"],
                            },
                            {
                                "query_id": "Q2",
                                "target_specialty": "radiology",
                                "intent": "verify_conflict",
                                "question": "请复核是否存在小叶中心结节。",
                                "context_fact_ids": ["P1"],
                                "source_specialties": ["pulmonology"],
                            },
                        ],
                        "conflicts": [dict(conflict_id="C", is_core=False, topic="结节",
                                           summary="小叶中心结节未核实", resolved=False)],
                        "chair_notes": "同时验证咨询与冲突复核。",
                    },
                )
            ]
        )

    res = run_chair_arbitration(
        _sample_state(has_hrct=True, with_fact_ids=True),
        age="65岁",
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert [q.intent for q in res.plan.dispatched_queries] == ["consult", "verify_conflict"]


@pytest.mark.parametrize(
    ("change", "expect_retry"),
    [
        (None, True),
        ({"conflict_id": "renamed"}, True),
        ({"topic": "另一个分歧"}, False),
        ({"is_core": False}, False),
    ],
)
def test_arbitration_cannot_drop_replace_or_downgrade_conflict(
    change: dict | None,
    expect_retry: bool,
) -> None:
    old = dict(conflict_id="stable", topic="病因", is_core=True, summary="意见未一致", resolved=False,
               current_impact="直接影响首选判断。")
    state = _sample_state().model_copy(update={"conflicts": [ConflictRecord(**old)]})
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        conflicts = [old | change | {"current_impact": ""}] if change else []
        if attempts == 2:
            conflicts = [old]
        return ModelResponse(parts=[ToolCallPart("final_result", dict(conflicts=conflicts))])

    result = run_chair_arbitration(state, model=FunctionModel(respond), config=LLMParams(max_steps=3),
                                   retriever=_StubRetriever(_make_retrieval_result()))
    assert attempts == (2 if expect_retry else 1)
    assert result.plan.conflicts == state.conflicts


def test_chair_receives_ct_quant_summary_and_allows_q1_fact_id() -> None:
    from mdd_orchestrator.chair import collect_board_fact_ids
    from tools.ct_quant.schema import (
        CTQuantRecord,
        EsophagusMetrics,
        EsophagusSegmentMetrics,
        LungLobeMetrics,
        LungMetrics,
        VesselMetrics,
    )

    quant = CTQuantRecord(
        obs_id="Q1",
        spacing_mm=(0.8, 0.8, 1.0),
        shape_xyz=(512, 512, 300),
        lung=LungMetrics(
            total_volume_ml=4200.0,
            right_volume_ml=2200.0,
            left_volume_ml=2000.0,
            lower_lobes_volume_ml=1400.0,
            lower_lobes_ratio_pct=33.3,
            lobes=[
                LungLobeMetrics(
                    lobe="lung_lower_lobe_right",
                    lobe_zh="右下叶",
                    volume_ml=700.0,
                    mean_hu=-680.0,
                    low_attenuation_pct=0.2,
                    high_attenuation_pct=30.0,
                    very_high_attenuation_pct=5.5,
                )
            ],
        ),
        vessels=VesselMetrics(
            mpa_diameter_3d_mm=24.0,
            mpa_diameter_2d_mm=29.5,
            aao_diameter_3d_mm=34.0,
            aao_diameter_2d_mm=35.0,
            pa_ao_ratio_3d=0.71,
            pa_ao_ratio_2d=0.84,
            slice_z=180,
            mpa_center_xy=(220.0, 240.0),
            aao_center_xy=(240.0, 280.0),
        ),
        esophagus=EsophagusMetrics(
            upper_mid=EsophagusSegmentMetrics(
                inscribed_median_mm=8.0,
                inscribed_p90_mm=10.0,
                inscribed_max_mm=12.0,
                equiv_max_mm=14.0,
                max_slice_z=200,
                max_center_xy=(250.0, 210.0),
            ),
            lower_third=EsophagusSegmentMetrics(
                inscribed_median_mm=11.0,
                inscribed_p90_mm=14.0,
                inscribed_max_mm=16.0,
                equiv_max_mm=18.0,
                max_slice_z=80,
                max_center_xy=(252.0, 205.0),
            ),
        ),
    )
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={"ct_quant": quant}
    )
    assert "Q1" in collect_board_fact_ids(state)

    seen_prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        from pydantic_ai.messages import UserPromptPart

        del info
        seen_prompts.append(
            "\n".join(
                str(p.content)
                for m in messages
                for p in getattr(m, "parts", [])
                if isinstance(p, UserPromptPart)
            )
        )
        return ModelResponse(parts=[ToolCallPart("final_result", {})])

    run_chair_arbitration(
        state,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=3),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert seen_prompts
    assert "ct_quant_summary" in seen_prompts[0]
    assert "定量只可核对已有 Q1" in seen_prompts[0]
    assert "极高衰减区(>-200HU) 5.50%" in seen_prompts[0]
    assert "2D 截面与 3D 空间内切径测量差异较大" in seen_prompts[0]


@pytest.mark.parametrize("blocker", [
    "empty", "pending", "core", "false_anchor", "critical_gap", "unreported_rebuttal", "negative_only",
])
def test_unsupported_stage3_is_retried_without_forcing_a_final_stage(blocker: str) -> None:
    state = _sample_state(with_fact_ids=blocker != "empty")
    if blocker == "pending":
        state.pending_facts = {"P1": "已送检待回报"}
    if blocker == "core":
        state.conflicts = [
            ConflictRecord(conflict_id="C", is_core=True, topic="病因", summary="未决", resolved=False)
        ]
    state.merged_evidence = MergedEvidenceSummary(updated_conflicts=state.conflicts)
    if blocker == "critical_gap":
        state.pending_facts = {"L2": "在途病因检查"}
    if blocker == "unreported_rebuttal":
        candidate = state.latest_opinions["rheumatology"].differential_diagnoses[0]
        candidate.diagnosis = "候选病因"
        candidate.supporting_fact_ids, candidate.opposing_fact_ids = ["P1"], ["S1"]
    if blocker == "negative_only":
        state.source_facts["P1"] = "检查阴性"
        state.polarities = {"P1": "negative"}
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            proof = assessment("候选病因", "P1", pending=state.pending_facts)
            if blocker == "false_anchor":
                proof.cases[0].applicability_fact_ids = ["伪造的未共享记录"]
            if blocker == "critical_gap":
                proof.gaps[0].impact = "diagnosis"
            args = dict(final_stage=3, stage_rationale="拟定明确诊断", admission=proof.model_dump(), conclusions=[dict(
                diagnosis="候选病因", priority="primary",
                supporting_fact_ids=["P1"], supporting_specialties=["pulmonology"], rationale="已评估",
            )], treatment_guidance=dict(
                core_strategy="暂缓", pre_treatment_safety="安全核查", monitoring_and_followup="复评",
                supportive_and_comorbidity_care="对症", withholding_reason="暂无指南依据",
            ))
        else:
            args = dict(final_stage=1, stage_rationale="基础证据不足", recommended_workups=[dict(
                item="病史", priority="essential", purpose="明确病程", expected_impact="判断进展",
                feasibility_note="可访谈",
            )])
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    result = run_meta_final(state, reviewed=None, model=FunctionModel(respond), config=LLMParams(max_steps=3),
                                 retriever=_StubRetriever(_make_retrieval_result()))
    assert attempts == 2 and result.decision.final_stage == 1


@pytest.mark.parametrize("invalid", [
    {"context_fact_ids": ["CT1"]},
    {"context_fact_ids": ["P1"], "clinical_hypothesis": "呼吸科高度怀疑某病"},
    {"clinical_hypothesis": "无依据的假设"},
])
def test_radiology_dispatch_checks_background_and_hypothesis(invalid: dict) -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        targets = info.output_tools[0].parameters_json_schema["$defs"]["TargetedQuery"]["properties"]
        assert "clinical_hypothesis" not in targets
        query = dict(query_id="Q1", target_specialty="radiology", question="复核空气潴留的分布及检查局限。")
        query.update(invalid if attempts == 1 else dict(context_fact_ids=["P1"]))
        return ModelResponse(parts=[ToolCallPart("final_result", dict(dispatched_queries=[query]))])

    result = run_chair_arbitration(
        _sample_state(with_fact_ids=True), model=FunctionModel(respond),
        config=LLMParams(max_steps=3), retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 2 and result.plan.dispatched_queries[0].context_fact_ids == ["P1"]


def test_only_board_cited_source_records_can_be_selected_as_radiology_context():
    state = _sample_state(with_fact_ids=True)
    state.latest_opinions["pulmonology"].objective_findings[0].supporting_fact_ids = ["CTD1", "L2"]
    state.source_facts["CTD1"] = "已共享的临床原文"
    state.pending_facts["L2"] = "送检未回报"
    attempts = []

    def respond(messages, info):
        targets = info.output_tools[0].parameters_json_schema["$defs"]["TargetedQuery"]["properties"]
        assert set(targets["context_fact_ids"]["items"]["enum"]) == {"CTD1", "S1"}
        attempts.append(1)
        return ModelResponse(parts=[ToolCallPart("final_result", dict(dispatched_queries=[
            dict(query_id="R", target_specialty="radiology", question="请复核分布。",
                 context_fact_ids=[["P1", "L2", "CTD1"][len(attempts) - 1]])
        ]))])

    result = run_chair_arbitration(
        state, model=FunctionModel(respond), config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert len(attempts) == 3
    assert result.plan.dispatched_queries[0].context_fact_ids == ["CTD1"]


def test_radiology_dispatch_clears_draft_objective_context_without_retry() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        query = dict(
            query_id="Q1",
            target_specialty="radiology",
            question="该分布是否累及胸膜下？",
            context_fact_ids=["P1"],
            objective_context="模型草填背景",
        )
        return ModelResponse(parts=[ToolCallPart("final_result", dict(dispatched_queries=[query]))])

    result = run_chair_arbitration(
        _sample_state(with_fact_ids=True), model=FunctionModel(respond),
        config=LLMParams(max_steps=3), retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 1
    assert result.plan.dispatched_queries[0].objective_context == ""


def test_usual_final_payload_is_compact_and_deduplicated() -> None:
    import json
    from schemas.mdd_state import ArbitrationRoundRecord, QueryResponse, TargetedQuery

    conflict = ConflictRecord(
        conflict_id="C1",
        is_core=True,
        topic="小叶中心结节",
        involved_specialties=["radiology", "pulmonology"],
        summary="已核实澄清",
        resolved=True,
        resolution_note="CT2 确认存在",
    )
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={
            "conflicts": [conflict],
            "arbitration_rounds": [
                ArbitrationRoundRecord(
                    round_index=1,
                    conflicts=[conflict],
                    consensus_points=["存在间质病变"],
                    dispatched_queries=[
                        TargetedQuery(
                            query_id="Q2",
                            target_specialty="radiology",
                            intent="verify_conflict",
                            question="上叶有无小叶中心结节？",
                            objective_context="[P1] 超长客观背景原文重复内容",
                        )
                    ],
                    responses=[
                        QueryResponse(
                            query_id="Q2",
                            target_specialty="radiology",
                            status="confirmed",
                            answer="CT2 确认存在上叶小叶中心结节。",
                            supporting_fact_ids=["CT2"],
                        )
                    ],
                    chair_notes="冗长主持备注",
                )
            ],
            "merged_evidence": MergedEvidenceSummary(
                confirmed_key_findings=["上叶小叶中心结节"],
                updated_conflicts=[conflict],
            ),
        }
    )

    seen_prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        from pydantic_ai.messages import UserPromptPart

        del info
        seen_prompts.append(
            "\n".join(
                str(p.content)
                for m in messages
                for p in getattr(m, "parts", [])
                if isinstance(p, UserPromptPart)
            )
        )
        args = dict(
            final_stage=1,
            stage_rationale="待补暴露史。",
            recommended_workups=[
                dict(
                    item="追问暴露史",
                    priority="essential",
                    purpose="明确潜在抗原",
                    expected_impact="区分病因",
                    feasibility_note="床旁即可完成",
                )
            ],
        )
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    run_meta_final(
        state, reviewed=None,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=3),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert seen_prompts
    raw = seen_prompts[0]
    assert "\n  " not in raw
    data = json.loads(raw)
    assert "conflicts" not in data
    assert "arbitration_rounds" not in data
    assert data["merged_evidence"]["updated_conflicts"][0]["conflict_id"] == "C1"
    assert data["recheck_responses"] == [
        {
            "round": 1,
            "query_id": "Q2",
            "target_specialty": "radiology",
            "question": "上叶有无小叶中心结节？",
            "status": "confirmed",
            "answer": "CT2 确认存在上叶小叶中心结节。",
            "supporting_fact_ids": ["CT2"],
        }
    ]
    assert "超长客观背景原文重复内容" not in raw
    assert "open_questions_for_other_specialties" not in raw


def test_arbitration_normalizes_non_rad_queries_dedup_ids_and_keeps_resolved_conflicts() -> None:
    resolved_old = ConflictRecord(
        conflict_id="C_OLD_RESOLVED",
        is_core=True,
        topic="胸膜增厚",
        involved_specialties=["radiology", "pulmonology"],
        summary="初评存疑",
        resolved=True,
        resolution_note="Pass 2 已核实无胸膜增厚",
    )
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={"conflicts": [resolved_old]}
    )
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        del messages, info
        attempts += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "dispatched_queries": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "pulmonology",
                                "question": "请核实既往吸烟史。",
                                "context_fact_ids": ["S1"],
                                "quantitative_only": True,
                                "source_specialties": ["radiology"],
                            },
                            {
                                "query_id": "Q1",
                                "target_specialty": "rheumatology",
                                "question": "请核实雷诺现象。",
                                "context_fact_ids": ["P1"],
                                "source_specialties": ["pulmonology"],
                            },
                        ],
                        # 故意漏抄已消解历史分歧 C_OLD_RESOLVED
                        "conflicts": [],
                    },
                )
            ]
        )

    res = run_chair_arbitration(
        state,
        age="65岁",
        model=FunctionModel(respond),
        config=LLMParams(max_steps=3),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 1
    assert len({q.query_id for q in res.plan.dispatched_queries}) == 2
    for q in res.plan.dispatched_queries:
        assert q.context_fact_ids == []
        assert "clinical_hypothesis" not in q.model_dump()
        assert q.quantitative_only is False
    assert [c.conflict_id for c in res.plan.conflicts] == ["C_OLD_RESOLVED"]


def test_arbitration_batches_multiple_hard_errors_into_single_retry() -> None:
    attempts = 0
    seen_retry_text: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        del info
        attempts += 1
        for msg in messages:
            for part in getattr(msg, "parts", []):
                if getattr(part, "outcome", None) == "retried":
                    seen_retry_text.append(str(getattr(part, "content", "")))
        if attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "dispatched_queries": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": "pathology",
                                    "question": "请核实病理",
                                    "source_specialties": ["pulmonology"],
                                },
                                {
                                    "query_id": "Q2",
                                    "target_specialty": "radiology",
                                    "question": "呼吸科高度怀疑 HP，请改判。",
                                    "context_fact_ids": ["P1"],
                                    "source_specialties": ["pulmonology"],
                                },
                            ],
                            "conflicts": [],
                        },
                    )
                ]
            )
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args={})])

    run_chair_arbitration(
        _sample_state(has_hrct=True, with_fact_ids=True),
        age="65岁",
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 2
    assert seen_retry_text
    assert "pathology" in seen_retry_text[-1]
    assert "中立" in seen_retry_text[-1] or "他科判断" in seen_retry_text[-1]


def test_evidence_merge_aligns_is_pending_flag_without_retry() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        assert "pending_gaps" not in info.output_tools[0].parameters_json_schema["properties"]
        attempts += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "established_phenotype": None,
                        "working_diagnosis": None,
                        "true_gaps": [
                            {
                                "item": "鸟类暴露史",
                                "source_specialties": ["pulmonology"],
                                "is_pending": True,
                                "reason_needed": "未采集",
                            }
                        ],
                    },
                )
            ]
        )

    res = run_evidence_merge(
        _sample_state(has_hrct=True).model_copy(update={"pending_facts": {"P1": "痰病原学培养"}}),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=3),
    )
    assert attempts == 1
    assert res.merged.pending_gaps[0].item == "痰病原学培养"
    assert res.merged.pending_gaps[0].is_pending is True
    assert res.merged.true_gaps[0].is_pending is False


def test_stage3_auto_appends_valid_tx_chunk_and_still_rejects_bad_or_non_tx_chunks() -> None:
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={"merged_evidence": MergedEvidenceSummary(confirmed_key_findings=["典型 UIP"])}
    )
    tx_res = _make_retrieval_result("chk-tx-ok")
    tx_res.chunks[0].meta = tx_res.chunks[0].meta.model_copy(update={"clinical_stages": ("治疗与干预",)})
    dx_res = _make_retrieval_result("chk-dx-only")
    _share_guidelines(state, tx_res, dx_res)

    attempts = 0

    def _stage3_payload(chunk_id: str) -> dict[str, Any]:
        return {
            "final_stage": 3,
            "admission": assessment("特发性肺纤维化", "CT1").model_dump(),
            "stage_rationale": "诊断明确。",
            "conclusions": [
                {
                    "diagnosis": "特发性肺纤维化",
                    "priority": "primary",
                    "rationale": "典型 UIP 影像。",
                    "supporting_fact_ids": ["CT1"],
                    "supporting_specialties": ["radiology"],
                }
            ],
            "treatment_guidance": {
                "medications": [
                    {
                        "drug": "模拟药",
                        "scope": "reference",
                        "dose": "5 mg",
                        "route": "口服",
                        "frequency": "每日一次",
                        "duration": "一周复评",
                        "adjustment": "不耐受时暂停",
                        "rationale": "参考方案",
                        "missing_inputs": ["肝功能"],
                        "chunk_id": chunk_id,
                    }
                ],
                "core_strategy": "评估抗纤维化治疗。",
                "pre_treatment_safety": "核查肝肾功能。",
                "supportive_and_comorbidity_care": "氧疗评估。",
                "monitoring_and_followup": "定期随访。",
                "cited_guidelines": [],
            },
        }

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        del messages, info
        attempts += 1
        if attempts == 1:
            return ModelResponse(parts=[ToolCallPart("final_result", _stage3_payload("chk-fake"))])
        if attempts == 2:
            return ModelResponse(parts=[ToolCallPart("final_result", _stage3_payload("chk-dx-only"))])
        return ModelResponse(parts=[ToolCallPart("final_result", _stage3_payload("chk-tx-ok"))])

    res = run_meta_final(
        state,
        reviewed=None,
        prior_retrieval_traces=[tx_res, dx_res],
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6, max_retries=3),
        retriever=_StubRetriever(tx_res),
    )
    assert attempts == 3
    assert res.decision.treatment_guidance is not None
    assert [c.chunk_id for c in res.decision.treatment_guidance.cited_guidelines] == ["chk-tx-ok"]
    assert res.decision.treatment_guidance.cited_guidelines[0].document_name == "001_ATS_ERS_ILD_2022.pdf"


def test_stage_one_ranks_hypotheses_without_promoting_a_diagnosis():
    state = _sample_state(has_hrct=False, with_fact_ids=True)
    state.merged_evidence = MergedEvidenceSummary()
    calls = []

    def respond(messages, info):
        calls.append(info)
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "final_stage": 1,
            "stage_rationale": "尚不能区分病因。",
            "conclusions": [{
                "diagnosis": "首选待排方向", "priority": "primary",
                "supporting_fact_ids": ["P1"],
                "supporting_specialties": ["pulmonology"], "rationale": "弥散受损。",
            }],
            "recommended_workups": [{
                "item": "胸部 CT", "priority": "essential", "purpose": "确认肺部病变。",
                "expected_impact": "区分不同模式。", "feasibility_note": "评估耐受情况。",
            }],
        })])

    decision = run_meta_final(
        state, reviewed=None, model=FunctionModel(respond),
        config=LLMParams(max_steps=3), retriever=_StubRetriever(_make_retrieval_result()),
    ).decision
    assert len(calls) == 1
    assert decision.final_stage == 1 and decision.conclusions[0].priority == "secondary"
    assert decision.conclusions[0].supporting_fact_ids == ["P1"]


def test_absent_scan_has_no_imaging_classification_or_components():
    attempts = []

    def respond(messages, info):
        schema = info.output_tools[0].parameters_json_schema
        gap = schema["$defs"]["GlobalEvidenceGap"]["properties"]
        assert "pathology" not in gap["source_specialties"]["items"]["enum"]
        assert not {"working_pattern", "pattern_components"}.intersection(schema["properties"])
        args = {"established_phenotype": None, "working_diagnosis": None}
        if not attempts:
            args.update(working_pattern="无法归类", pattern_components=["OP型", "NSIP型"])
        elif len(attempts) == 1:
            args.update(pattern_choice="P1", pattern_order=["P1"])
        attempts.append(args)
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    merged = run_evidence_merge(
        _sample_state(has_hrct=False), model=FunctionModel(respond), config=LLMParams(max_steps=4, max_retries=2),
    ).merged
    assert len(attempts) == 3
    assert merged.selected_pattern(None) is None and not merged.pattern_order


def test_recheck_materials_describe_only_accessible_records():
    state = _sample_state(has_hrct=False, with_fact_ids=True)
    assert set(recheck_materials(state)) == {"pulmonology", "rheumatology"}
    state.active_specialties.append("pathology")
    state.has_hrct = True
    state.visual_review_scope = "本次仅可查看吸气相。"
    materials = recheck_materials(state)
    assert "书面病理报告" in materials["pathology"]
    assert state.visual_review_scope in materials["radiology"]
    assert "无可核对的定量" in materials["radiology"]
    assert "无法新增" in materials["radiology"]
    assert "百分比区间" in materials["radiology"]
    assert "未记录不能推断未查" in materials["pulmonology"] == materials["rheumatology"]


def test_missing_quant_blocks_only_measurement_queries():
    from schemas.mdd_state import TargetedQuery

    state = _sample_state(has_hrct=True, with_fact_ids=True)
    missing = TargetedQuery(query_id="q", target_specialty="radiology",
                            question="复核实测数值", quantitative_only=True)
    allowed = missing.model_copy(update={"question": "核实受累分布", "quantitative_only": False})
    attempts = []

    def respond(messages, info):
        query = allowed if attempts else missing
        attempts.append(query)
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "dispatched_queries": [query.model_dump()],
        })])

    run_chair_arbitration(
        state, model=FunctionModel(respond), config=LLMParams(max_steps=3),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == [missing, allowed]


def _state_with_pattern(pattern, components=()):
    state = _sample_state(has_hrct=True, with_fact_ids=True)
    candidate = PatternCandidate(
        pattern=pattern, components=list(components), supporting_fact_ids=["CT1"],
        rationale="原始图像已核实受累区域和分布。", reconsider_if="复核分布不符。",
    )
    initial = state.initial_opinions["radiology"].model_copy(update={"pattern_candidates": [candidate]})
    state.initial_opinions["radiology"] = initial
    state.latest_opinions["radiology"] = initial.model_copy(deep=True)
    return state


def test_clinical_fact_with_ct_prefix_cannot_anchor_an_imaging_pattern():
    initial = _state_with_pattern("OP型").initial_opinions["radiology"]
    merged = MergedEvidenceSummary(pattern_order=["P1"], pattern_choice="P1",
                                   pattern_reason="只有临床事实。", pattern_fact_ids=["CTD1"])
    with pytest.raises(ValueError, match="图像"):
        merged.selected_pattern(initial, facts={"CTD1", "CT1"})


@pytest.mark.parametrize("question", ["为何不是BIP？", "请新增P2模式。", "可否采用UIP+NSIP？"])
def test_radiology_question_cannot_introduce_unproposed_pattern(question):
    state = _state_with_pattern("UIP型")
    questions = []

    def respond(messages, info):
        text = question if not questions else "请核查双下肺蜂窝征及其分布。"
        questions.append(text)
        return ModelResponse(parts=[ToolCallPart("final_result", {"dispatched_queries": [
            dict(query_id="Q", target_specialty="radiology", question=text),
        ]})])

    result = run_chair_arbitration(
        state, model=FunctionModel(respond), config=LLMParams(max_steps=3),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert len(questions) == 2 and result.plan.dispatched_queries[0].question == questions[1]


def test_merge_preserves_supported_pattern_when_no_etiology_was_proposed():
    state = _state_with_pattern("OP型")

    def respond(messages, info):
        schema = info.output_tools[0].parameters_json_schema
        assert "working_diagnosis" not in schema["required"]
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "established_phenotype": None, "pattern_choice": "P1", "pattern_order": ["P1"],
            "pattern_fact_ids": ["CT1"], "pattern_reason": "分布仍符合初评。",
            "etiology_limitation": "尚无足以区分不同病因的证据。",
        })])

    result = run_evidence_merge(
        state, model=FunctionModel(respond), config=LLMParams(max_retries=0, max_steps=2),
    ).merged
    assert result.working_diagnosis is None
    assert result.selected_pattern(state.initial_opinions["radiology"]).pattern == "OP型"
    assert result.etiology_limitation


def test_merge_inherits_all_components_of_the_radiology_mixed_pattern():
    state = _state_with_pattern("混合型", ["UIP型", "BIP型"])
    attempts = []

    def respond(messages, info):
        args = dict(established_phenotype=None, pattern_choice="P1", pattern_order=["P1"],
                    pattern_fact_ids=["CT1"], pattern_reason="两种形态并存的原始证据未变。")
        if not attempts:
            args["pattern_components"] = ["UIP型"]
        elif len(attempts) == 1:
            args.update(pattern_choice="P2", pattern_order=["P2"])
        attempts.append(args)
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    result = run_evidence_merge(
        state, model=FunctionModel(respond), config=LLMParams(max_retries=2, max_steps=4),
    ).merged
    assert len(attempts) == 3
    assert result.selected_pattern(state.initial_opinions["radiology"]).components == ["UIP型", "BIP型"]


@pytest.mark.parametrize("scenario", ["upgrade", "transfer", "merge", "repeated", "revised", "other_role"])
def test_arbitration_distinguishes_new_tasks_from_duplicate_calls(scenario):
    from schemas.mdd_state import ArbitrationRoundRecord, QueryResponse, TargetedQuery

    state = _sample_state()
    query = TargetedQuery(query_id="old", target_specialty="radiology", question="有无小叶中心结节？")
    old = QueryResponse(query_id="old", target_specialty="radiology", answer="既有观察无法确定。",
                        status="limited_by_exam")
    if scenario == "transfer":
        old = old.model_copy(update={"status": "confirmed", "answer": "已证实小叶中心结节。",
                                     "supporting_fact_ids": ["CT1"]})
    if scenario != "merge":
        state.current_round = 1
        state.arbitration_rounds = [
            ArbitrationRoundRecord(round_index=1, dispatched_queries=[query], responses=[old])
        ]
    if scenario in {"revised", "other_role"}:
        state.current_round = 2
        state.max_rounds = None
        role = "radiology" if scenario == "revised" else "pulmonology"
        updated = state.latest_opinions[role].model_copy(update={"clinical_summary": "复核后已更正原判断。"})
        state.latest_opinions[role] = updated
        state.arbitration_rounds.append(ArbitrationRoundRecord(round_index=2, opinion_updates={role: updated}))
    current = query.model_copy(update={
        "query_id": "new", "intent": "verify_conflict" if scenario == "upgrade" else "consult",
        "reassess_by": ["pulmonology"],
    })
    requests = [current.model_dump()]
    if scenario == "merge":
        requests.append(dict(requests[0], query_id="alternative", reassess_by=["rheumatology"],
                             intent="verify_conflict"))

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "dispatched_queries": requests, "conflicts": [
                dict(conflict_id="C", is_core=False, topic="结节", summary="未核实", resolved=False)
            ],
        })])

    res = run_chair_arbitration(state, age="65岁", model=FunctionModel(respond),
                                config=LLMParams(max_steps=3), retriever=_StubRetriever(_make_retrieval_result()))
    sent = res.plan.dispatched_queries
    if scenario in {"repeated", "other_role"}:
        assert not sent
    elif scenario == "revised":
        assert sent == [current]
    elif scenario == "transfer":
        assert len(sent) == 1 and sent[0].target_specialty == "pulmonology"
        assert "CT1" in sent[0].objective_context and "已证实" in sent[0].objective_context
    else:
        assert len(sent) == 1 and sent[0].intent == "verify_conflict"
        assert sent[0].reassess_by == (["pulmonology", "rheumatology"] if scenario == "merge" else ["pulmonology"])


def test_pending_workup_is_tracked_once_by_usual_final():
    from schemas.mdd_state import GlobalEvidenceGap
    state = _sample_state()
    state.pending_facts = {"L1": "痰培养"}
    state.merged_evidence = MergedEvidenceSummary(
        pending_gaps=[GlobalEvidenceGap(item="痰培养", is_pending=True, reason_needed="已有送检记录")]
    )

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart("final_result", dict(
            final_stage=1, stage_rationale="等待结果", recommended_workups=[dict(
                item="痰培养", priority="essential", purpose="查明病原", expected_impact="明确后续处理",
                feasibility_note="核对已送检报告",
            )],
        ))])

    result = run_meta_final(state, reviewed=None, model=FunctionModel(respond), config=LLMParams(max_steps=3),
                                 retriever=_StubRetriever(_make_retrieval_result()))
    assert [w.item for w in result.decision.recommended_workups] == ["追踪已送检结果：痰培养"]


@pytest.mark.parametrize("constraint", ["safety", "age", "population"])
def test_stage3_checks_prerequisites_and_prior_guideline_population(constraint):
    from schemas.mdd_state import DiagnosticConclusion
    state = _sample_state(with_fact_ids=True)
    state.base_anchors.age = {"safety": "65岁", "age": None, "population": "8岁"}[constraint]
    state.source_facts = {"P1": "已记录的临床检查"}
    state.merged_evidence = MergedEvidenceSummary(working_diagnosis=DiagnosticConclusion(
        diagnosis="合成诊断", priority="primary", rationale="模拟依据",
        supporting_fact_ids=["P1"], supporting_specialties=["pulmonology"],
    ))
    tx = _make_retrieval_result("tx")
    _share_guidelines(state, tx)
    tx.chunks[0].meta = tx.chunks[0].meta.model_copy(update={"clinical_stages": ("治疗与干预",), "population": "成人"})
    state.merged_evidence.safety_holds = ["安全前提"] if constraint == "safety" else []
    calls = []

    def respond(messages, info):
        calls.append(1)
        treatment = dict(
            core_strategy="模拟处理", pre_treatment_safety="评估安全性",
            supportive_and_comorbidity_care="支持措施", monitoring_and_followup="定期评估",
        )
        if len(calls) == 1:
            treatment["medications"] = [dict(
                drug="模拟药", scope="individualized", dose="模拟剂量", route="模拟途径", frequency="模拟频次",
                duration="复评", adjustment="暂缓", rationale="模拟理由", chunk_id="tx", missing_inputs=[],
                safety_assessment="自称已核查", supporting_fact_ids=["P1"],
            )]
        else:
            treatment["medications"] = []
            treatment["withholding_reason"] = "安全依据不足，复核后再评估。"
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "treatment_guidance": treatment, "final_stage": 3, "stage_rationale": "模拟依据",
            "admission": assessment("合成诊断", "P1").model_dump(),
            "conclusions": [state.merged_evidence.working_diagnosis.model_dump()],
        })])

    result = run_meta_final(
        state, reviewed=None, model=FunctionModel(respond), config=LLMParams(max_steps=4),
        prior_retrieval_traces=[tx], retriever=_StubRetriever(tx),
    )
    assert len(calls) == 2
    assert result.decision.final_stage == 3 and not result.decision.treatment_guidance.medications
    if constraint == "safety":
        assert "安全前提" in result.decision.treatment_guidance.pre_treatment_safety


def test_chair_gets_exact_shared_records_in_all_three_tasks():
    import json
    from schemas.mdd_state import ArbitrationRoundRecord, QueryResponse, TargetedQuery

    state = _sample_state(with_fact_ids=True)
    state.latest_opinions["rheumatology"].differential_diagnoses[0].opposing_fact_ids = ["L1"]
    state.arbitration_rounds = [ArbitrationRoundRecord(
        round_index=1,
        dispatched_queries=[TargetedQuery(query_id="q", target_specialty="pulmonology", question="复核？")],
        responses=[QueryResponse(query_id="q", target_specialty="pulmonology", status="confirmed",
                                 answer="有记录", supporting_fact_ids=["R1"])],
    )]
    shared = {"P1": "DLCO 42%", "S1": "原始病史", "L1": "读数低于检出限", "R1": "复核记录"}
    state.source_facts = {**shared, "Z": "未共享内容"}
    state.pending_facts = {"W": "另项待回报"}
    seen = []

    def respond(messages, info):
        payload = json.loads(next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)))
        assert payload["source_facts"] == shared
        assert payload["pending_facts"] == state.pending_facts
        assert "未共享内容" not in str(payload)
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "dispatched_queries" in props:
            seen.append("discuss")
            args = {}
        elif "resolved_false_gaps" in props:
            seen.append("merge")
            args = {"established_phenotype": None}
        else:
            seen.append("final")
            args = dict(final_stage=1, stage_rationale="资料不足", recommended_workups=[dict(
                item="追问暴露史", priority="essential", purpose="核实", expected_impact="明确病因",
                feasibility_note="床旁询问",
            )])
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    kwargs = dict(model=FunctionModel(respond), config=LLMParams(max_steps=2))
    retriever = _StubRetriever(_make_retrieval_result())
    run_chair_arbitration(state, retriever=retriever, **kwargs)
    state.merged_evidence = run_evidence_merge(state, **kwargs).merged
    run_meta_final(state, reviewed=None, retriever=retriever, **kwargs)
    assert seen == ["discuss", "merge", "final"]
