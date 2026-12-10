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
    run_baseline_gating,
    run_chair_arbitration,
    run_evidence_merge,
)
from schemas.mdd_state import ConflictRecord, MergedEvidenceSummary, SharedMDDState
from schemas.specialist_opinion import DifferentialCandidate, ReasoningItem, SpecialistOpinion
from tools.ragflow.retrieve import (
    DocumentMeta,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
)


class _StubRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.calls: list[tuple[str, RetrievalFilter | None]] = []
        self._result = result

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        self.calls.append((query, filt))
        return self._result


def _make_retrieval_result(chunk_id: str = "chk-chair-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-001",
        document_name="001_ATS_ERS_ILD_2022.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("诊断与鉴别",),
        disease_domains=("通用ILD",),
        special_scenarios=("常规",),
        population="成人",
        region_scope="国际",
        evidence_level="循证临床指南",
        publication_year=2022,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-001",
        document_name="001_ATS_ERS_ILD_2022.pdf",
        content="Multidisciplinary discussion improves diagnostic confidence in fibrotic ILD.",
        similarity=0.88,
        meta=meta,
    )
    return RetrievalResult(
        query="MDD fibrotic ILD diagnostic criteria",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )


def _sample_state(*, has_hrct: bool = True, with_fact_ids: bool = False) -> SharedMDDState:
    op_rad = SpecialistOpinion(
        case_id="case_03",
        specialty="radiology",
        clinical_summary="双肺胸膜下网格伴牵拉性支扩。" if has_hrct else "缺本次胸部 HRCT 影像。",
        reasoning_chain=(
            [
                ReasoningItem(
                    dimension="纤维化分布",
                    finding="双下肺胸膜下网格影",
                    supporting_fact_ids=["CT1"] if has_hrct else [],
                )
            ]
            if with_fact_ids
            else []
        ),
    )
    op_pul = SpecialistOpinion(
        case_id="case_03",
        specialty="pulmonology",
        clinical_summary="慢性劳力性气促伴弥散减低。",
        reasoning_chain=(
            [
                ReasoningItem(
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
                    support_strength="moderate",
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
        ablation_mode="A",
        max_rounds=2,
        current_round=0,
        active_specialties=["radiology", "pulmonology", "rheumatology"],
        has_hrct=has_hrct,
        initial_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
        latest_opinions={"radiology": op_rad, "pulmonology": op_pul, "rheumatology": op_rheu},
    )


def test_arbitration_blocks_inactive_pathology_and_missing_hrct_radiology() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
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
                        "resolved_false_gaps": [
                            {
                                "original_specialty": "pulmonology",
                                "item": "自身抗体谱",
                                "resolved_by_specialty": "rheumatology",
                                "evidence_summary": "风湿科已确认全套自身抗体阴性",
                            }
                        ],
                        "pending_gaps": [],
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


def test_baseline_gating_all_domains_rag_and_citation_validation() -> None:
    state = _sample_state(has_hrct=True).model_copy(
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
                                    "support_strength": "moderate",
                                    "rationale": "临床与影像方向相容。",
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
                                "support_strength": "moderate",
                                "rationale": "临床与影像方向相容。",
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
                                "cited_guidelines": [],
                            }
                        ],
                    },
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-chair-01"))
    res = run_baseline_gating(
        state,
        age="65岁",
        prior_retrieval_traces=[],
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )
    assert attempts == 3
    assert "风湿免疫相关ILD" in str(seen_schema)
    assert res.decision.final_stage == 2
    assert res.decision.stage_cited_guidelines[0].chunk_id == "chk-chair-01"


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
        topic="小叶中心结节是否存在",
        involved_specialties=["radiology", "pulmonology"],
        summary="初评未明确说明",
        resolved=False,
        resolution_note="",
    )
    state = _sample_state(has_hrct=True).model_copy(update={"conflicts": [prior_conflict]})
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
                            "resolved_false_gaps": [],
                            "pending_gaps": [],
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
                            "resolved_false_gaps": [],
                            "pending_gaps": [],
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
                        "resolved_false_gaps": [],
                        "pending_gaps": [],
                        "true_gaps": [],
                        "confirmed_key_findings": ["已排除小叶中心结节"],
                        "updated_conflicts": [
                            {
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


def test_baseline_gating_rejects_inactive_supporting_specialties_bad_facts_and_doc_mismatch() -> None:
    state = _sample_state(has_hrct=True, with_fact_ids=True).model_copy(
        update={
            "merged_evidence": MergedEvidenceSummary(
                confirmed_key_findings=["胸膜下网格", "DLCO 减低", "自身抗体阴性"]
            )
        }
    )
    prior_trace = [_make_retrieval_result("chk-chair-01")]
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
                    "support_strength": "moderate",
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
                    "cited_guidelines": [],
                }
            ],
        }

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # 指南 chunk_id 真实但 document_name 错配
            args = _valid_args(doc_name="wrong_doc.pdf")
        elif attempts == 2:
            # 把未参会的病理科列为支持专科
            args = _valid_args(specs=["radiology", "pathology"])
        elif attempts == 3:
            # 引用未在共享板出现的事实编号
            args = _valid_args(fact_ids=["CT1", "H99"])
        elif attempts == 4:
            # 共享板有事实编号却留空 supporting_fact_ids
            args = _valid_args(fact_ids=[])
        else:
            args = _valid_args()
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=args)])

    res = run_baseline_gating(
        state,
        age="65岁",
        prior_retrieval_traces=prior_trace,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=8, max_retries=4),
        retriever=_StubRetriever(_make_retrieval_result("chk-chair-01")),
    )
    assert attempts == 5
    assert res.decision.conclusions[0].supporting_specialties == ["radiology", "pulmonology"]
    assert res.decision.conclusions[0].supporting_fact_ids == ["CT1", "P1"]
