"""agents/rheumatology_agent/agent.py：团队规约拼接、边界隔离、工具循环、引用校验、上限控制与稀疏病例收口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import load_shared_mental_model
from agents.rheumatology_agent import (
    build_system_prompt,
    infer_population_group,
    run_rheumatology_recheck,
    run_rheumatology_review,
)
from configs.llm_config import LLMParams
from intake.project import build_case_views
from schemas.case_views import BaseAnchors, CaseInput, RheumatologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import make_intake
from tools.ragflow.retrieve import (
    DocumentMeta,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
)


class _StubRetriever:
    def __init__(
        self, result: RetrievalResult | None = None, *, error: Exception | None = None
    ) -> None:
        self.calls: list[tuple[str, RetrievalFilter | None]] = []
        self._result = result
        self._error = error

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        self.calls.append((query, filt))
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _make_retrieval_result(chunk_id: str = "chk-ctd-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-050",
        document_name="050_特发性炎性肌病相关间质性肺疾病诊断和治疗中国专家共识.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("诊断与鉴别",),
        disease_domains=("风湿免疫相关ILD",),
        special_scenarios=("常规",),
        population="成人",
        region_scope="中国",
        evidence_level="专家共识与建议",
        publication_year=2022,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-050",
        document_name="050_特发性炎性肌病相关间质性肺疾病诊断和治疗中国专家共识.pdf",
        content="抗合成酶抗体综合征常见临床特征包括 ILD、肌炎、关节炎、雷诺现象、发热及技工手。",
        similarity=0.84,
        meta=meta,
    )
    return RetrievalResult(
        query="抗合成酶综合征 抗EJ抗体 雷诺现象 antisynthetase syndrome",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )


def _sample_rheumatology_view(*, age: str | None = "47岁") -> RheumatologyView:
    intake = make_intake("case_16")
    intake = intake.model_copy(
        update={
            "base_anchors": BaseAnchors(
                age=age,
                sex="女",
                bmi=None,
            )
        }
    )
    case_views = build_case_views(
        CaseInput(case_id="case_16", raw_text="原始大病历文本"),
        intake,
    )
    return case_views.rheumatology_view


def _opinion_payload(
    *,
    case_id: str = "wrong_case",
    specialty: str = "rheumatology",
    chunk_id: str = "chk-ctd-01",
    include_citation: bool = True,
    differentials: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    citations = (
        [
            {
                "chunk_id": chunk_id,
                "document_name": "050_特发性炎性肌病相关间质性肺疾病诊断和治疗中国专家共识.pdf",
                "key_point": "抗合成酶抗体阳性伴雷诺现象提示抗合成酶综合征相关 ILD 方向。",
            }
        ]
        if include_citation
        else []
    )
    default_differentials = [
        {
            "diagnosis": "抗合成酶综合征相关间质性肺疾病（CTD-ILD）",
            "support_strength": "strong",
            "supporting_fact_ids": ["R1", "R2", "S1"],
            "against_or_limiting_points": ["尚缺肌酶与肌无力评估记录"],
            "cross_specialty_dependencies": ["需影像确认双下肺胸膜下 NSIP 或 OP 形态特征"],
            "rationale": "抗 EJ 抗体阳性合并多年雷诺现象及炎症指标升高，高度支持抗合成酶综合征相关 ILD。",
        }
    ]
    return {
        "case_id": case_id,
        "specialty": specialty,
        "clinical_summary": "存在抗 EJ 与抗 SSA/Ro52 阳性伴雷诺现象，高度提示抗合成酶综合征方向。",
        "reasoning_chain": [
            {
                "dimension": "自身抗体谱与肺外表现关联",
                "finding": "抗 EJ 阳性合并雷诺现象5年，符合抗合成酶综合征特征谱。",
                "supporting_fact_ids": ["R1", "R2"],
                "cited_chunk_ids": [chunk_id] if include_citation else [],
            }
        ],
        "differential_diagnoses": (
            default_differentials if differentials is None else differentials
        ),
        "evidence_gaps": [
            {
                "item": "血清肌酶谱（CK、LDH）及近端肌力、技工手/皮疹专项查体",
                "reason_needed": "明确抗合成酶综合征是否存在肌肉或皮肤受累及活动度评估。",
                "is_pending": False,
            }
        ],
        "cross_specialty_queries": [
            {
                "target_specialty": "radiology",
                "question": "请核查双下肺外周及支气管血管束分布、网格、磨玻璃影、实变或胸腔积液征象。",
                "clinical_context": "抗 EJ 阳性伴慢性气促及雷诺现象。",
            }
        ],
        "cited_guidelines": citations,
    }


def _collect_user_prompt(messages: list[ModelMessage]) -> str:
    parts: list[str] = []
    for msg in messages:
        for part in getattr(msg, "parts", []):
            if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                parts.append(part.content)
    return "\n".join(parts)


def test_shared_mental_model_and_system_prompt_composition() -> None:
    shared = load_shared_mental_model()
    assert 100 <= len(shared) <= 250
    assert "不属于本专科的部分" in shared

    agent_dir = Path(__file__).resolve().parents[1] / "agents" / "rheumatology_agent"
    assert not (agent_dir / "prompt.md").exists()

    prompts_dir = agent_dir / "prompts"
    parts = [
        (prompts_dir / name).read_text(encoding="utf-8").strip()
        for name in ("clinical_reasoning.md", "rag_tool.md", "initial_review.md")
    ]
    assert all(parts)

    system_prompt = build_system_prompt()
    assert system_prompt == "\n\n".join([shared, *parts])


def test_tool_schema_restricts_to_rheumatology_and_general_domains() -> None:
    seen_schemas: list[dict[str, Any]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = next(t for t in info.function_tools if t.name == "search_guidelines")
        seen_schemas.append(tool.parameters_json_schema)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(include_citation=False),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    result = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )
    assert isinstance(result.opinion, SpecialistOpinion)
    assert len(seen_schemas) == 1

    schema = seen_schemas[0]
    assert "disease_domains" in schema.get("required", [])
    schema_text = str(schema)
    assert "风湿免疫相关ILD" in schema_text
    assert "通用ILD" in schema_text
    for excluded_domain in (
        "过敏性肺炎",
        "纤维化性ILD与IPF/PPF",
        "职业与粉尘相关ILD",
        "感染相关ILD",
    ):
        assert excluded_domain not in schema_text


def test_tool_use_loop_isolation_and_case_alignment() -> None:
    captured_user_prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured_user_prompts.append(_collect_user_prompt(messages))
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
                            "query": "抗合成酶综合征 抗EJ抗体 antisynthetase syndrome",
                            "disease_domains": ["风湿免疫相关ILD"],
                            "clinical_stages": ["诊断与鉴别"],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        case_id="tampered_id",
                        specialty="pulmonology",
                        chunk_id="chk-ctd-01",
                    ),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-ctd-01"))
    run_result = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(age="47岁"),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert run_result.opinion.case_id == "case_16"
    assert run_result.opinion.specialty == "rheumatology"
    assert len(run_result.retrieval_trace) == 1
    assert run_result.retrieval_trace[0].chunks[0].chunk_id == "chk-ctd-01"

    assert len(retriever.calls) == 1
    query, filt = retriever.calls[0]
    assert "antisynthetase syndrome" in query
    assert filt is not None
    assert filt.disease_domains == ["风湿免疫相关ILD"]
    assert filt.clinical_stages == ["诊断与鉴别"]
    assert filt.population_group == "adult"
    assert filt.allowed_domains == ["风湿免疫相关ILD", "通用ILD"]

    prompt_text = captured_user_prompts[0]
    assert "case_16" in prompt_text
    assert "47岁女性，活动后胸闷气促半年，慢性起病" in prompt_text
    assert "抗EJ阳性" in prompt_text
    assert "雷诺现象" in prompt_text
    assert "ESR 89 mm/1h" in prompt_text
    assert "DLCO占预计值33.8%" not in prompt_text
    assert "原始大病历文本" not in prompt_text


def test_fabricated_chunk_id_triggers_retry_and_recovers() -> None:
    calls = {"count": 0}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["count"] += 1
        if calls["count"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={
                            "query": "CTD-ILD diagnosis",
                            "disease_domains": ["风湿免疫相关ILD"],
                        },
                    )
                ]
            )
        if calls["count"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_opinion_payload(chunk_id="chk-fabricated-999"),
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(chunk_id="chk-real-01"),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-real-01"))
    run_result = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert calls["count"] == 3
    assert run_result.opinion.cited_guidelines[0].chunk_id == "chk-real-01"


def test_max_steps_limit_raises_usage_limit_exceeded() -> None:
    def keep_searching(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="search_guidelines",
                    args={
                        "query": "SARD-ILD screening",
                        "disease_domains": ["风湿免疫相关ILD"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    with pytest.raises(UsageLimitExceeded):
        run_rheumatology_review(
            "case_16",
            _sample_rheumatology_view(),
            model=FunctionModel(keep_searching),
            config=LLMParams(max_steps=2),
            retriever=retriever,
        )
    assert len(retriever.calls) == 2


def test_infer_population_group_and_forwards_pediatric_guard() -> None:
    assert infer_population_group("67 岁") == "adult"
    assert infer_population_group("18岁") == "adult"
    assert infer_population_group(None) == "adult"
    assert infer_population_group("12岁") == "pediatric"
    assert infer_population_group("8个月") == "pediatric"

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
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
                            "query": "儿童 CTD-ILD",
                            "disease_domains": ["风湿免疫相关ILD"],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(include_citation=False),
                )
            ]
        )

    empty_pediatric = RetrievalResult(
        query="儿童 CTD-ILD",
        chunks=[],
        applied_stage="empty_catalog",
        matched_document_count=0,
        note="当前知识库未覆盖儿科指南证据，无法判断；严禁拿成人指南兜底。",
    )
    retriever = _StubRetriever(empty_pediatric)
    run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(age="12岁"),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )

    _, filt = retriever.calls[0]
    assert filt is not None
    assert filt.population_group == "pediatric"


def test_retriever_error_is_propagated_not_swallowed() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="search_guidelines",
                    args={
                        "query": "IPAF criteria",
                        "disease_domains": ["风湿免疫相关ILD"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(error=RuntimeError("RAGFlow unavailable"))
    with pytest.raises(RuntimeError, match="RAGFlow unavailable"):
        run_rheumatology_review(
            "case_16",
            _sample_rheumatology_view(),
            model=FunctionModel(respond),
            config=LLMParams(max_steps=4),
            retriever=retriever,
        )


def test_empty_disease_domains_triggers_model_retry_without_calling_retriever() -> None:
    calls = {"count": 0}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["count"] += 1
        if calls["count"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={"query": "CTD-ILD 分类", "disease_domains": []},
                    )
                ]
            )
        if calls["count"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={"query": "CTD-ILD 分类", "disease_domains": ["通用ILD"]},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(chunk_id="chk-ctd-01"),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-ctd-01"))
    run_result = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert calls["count"] == 3
    assert len(retriever.calls) == 1
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].disease_domains == ["通用ILD"]
    assert run_result.opinion.cited_guidelines[0].chunk_id == "chk-ctd-01"


def test_sparse_empty_rheumatology_facts_allows_empty_differentials() -> None:
    sparse_view = RheumatologyView(
        base_anchors=BaseAnchors(age="62岁", sex="男", bmi=None),
        chief_complaint_brief="62岁男性，干咳气促半年，慢性起病",
        rheumatology_facts=[],
        shared_clinical_facts=[],
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payload = _opinion_payload(
            case_id="case_sparse",
            include_citation=False,
            differentials=[],
        )
        payload["reasoning_chain"] = [
            {
                "dimension": "免疫与肺外线索核查",
                "finding": "无已记录自身抗体或肺外风湿体征，保持待补查结论。",
                "supporting_fact_ids": [],
                "cited_chunk_ids": [],
            }
        ]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=payload,
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    run_result = run_rheumatology_review(
        "case_sparse",
        sparse_view,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )

    assert run_result.opinion.case_id == "case_sparse"
    assert run_result.opinion.specialty == "rheumatology"
    assert run_result.opinion.differential_diagnoses == []
    assert len(run_result.opinion.evidence_gaps) == 1


def test_rheumatology_recheck_verifies_prior_citations_and_aligns_specialty() -> None:
    prior_opinion = SpecialistOpinion.model_validate(_opinion_payload(chunk_id="chk-ctd-01"))
    prior_retrieval = [_make_retrieval_result("chk-ctd-01")]
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="rheumatology",
            question="请核查是否记录口干、眼干或肌炎抗体结果。",
            objective_context="影像提示下叶胸膜下保留区倾向。",
            source_specialties=["radiology"],
        )
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "pulmonology",
                                "status": "confirmed",
                                "answer": "已查抗 EJ 与抗 SSA/Ro52kD 阳性（R2）。",
                                "supporting_fact_ids": ["R2"],
                                "cited_chunk_ids": ["chk-ctd-01"],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="tampered", specialty="pulmonology", chunk_id="chk-ctd-01"
                        ),
                    },
                )
            ]
        )

    recheck_res = run_rheumatology_recheck(
        "case_16",
        _sample_rheumatology_view(),
        prior_opinion=prior_opinion,
        queries=queries,
        prior_retrieval_trace=prior_retrieval,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result("chk-ctd-02")),
    )

    assert recheck_res.result.responses[0].target_specialty == "rheumatology"
    assert recheck_res.result.updated_opinion.case_id == "case_16"
    assert recheck_res.result.updated_opinion.specialty == "rheumatology"


def test_rheumatology_rejects_fabricated_fact_id_and_mismatched_doc_name() -> None:
    doc_attempts = 0

    def respond_bad_doc(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal doc_attempts
        doc_attempts += 1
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
                        args={"query": "CTD-ILD", "disease_domains": ["风湿免疫相关ILD"]},
                    )
                ]
            )
        if doc_attempts == 2:
            bad_doc = _opinion_payload(chunk_id="chk-ctd-01")
            bad_doc["cited_guidelines"][0]["document_name"] = "mismatched.pdf"
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=bad_doc)]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(chunk_id="chk-ctd-01"),
                )
            ]
        )

    res_doc = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(),
        model=FunctionModel(respond_bad_doc),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-ctd-01")),
    )
    assert doc_attempts == 3

    fact_attempts = 0

    def respond_bad_fact(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fact_attempts
        fact_attempts += 1
        if fact_attempts == 1:
            bad_fact = _opinion_payload(include_citation=False)
            bad_fact["differential_diagnoses"][0]["supporting_fact_ids"] = ["P1"]
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=bad_fact)]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(include_citation=False),
                )
            ]
        )

    res_fact = run_rheumatology_review(
        "case_16",
        _sample_rheumatology_view(),
        model=FunctionModel(respond_bad_fact),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-ctd-01")),
    )
    assert fact_attempts == 2
    assert res_doc.opinion.cited_guidelines[0].chunk_id == "chk-ctd-01"
    assert res_fact.opinion.differential_diagnoses[0].supporting_fact_ids == ["R1", "R2", "S1"]
