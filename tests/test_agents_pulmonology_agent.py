"""agents/pulmonology_agent/agent.py：团队规约拼接、边界隔离、工具循环、引用校验与上限控制。"""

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
from agents.pulmonology_agent import (
    build_system_prompt,
    infer_population_group,
    run_pulmonology_recheck,
    run_pulmonology_review,
)
from configs.llm_config import LLMParams
from intake.project import build_case_views
from schemas.case_views import BaseAnchors, PulmonologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import decode_clinical_record, make_case_input
from tools.ragflow.retrieve import (
    DocumentMeta,
    RetrievalFilter,
    RetrievalResult,
    RetrievedChunk,
)


class _StubRetriever:
    def __init__(self, result: RetrievalResult | None = None, *, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, RetrievalFilter | None]] = []
        self._result = result
        self._error = error

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        self.calls.append((query, filt))
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _make_retrieval_result(chunk_id: str = "chk-hp-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-056",
        document_name="056_1-s2.0-S0012369221006863-main.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("诊断与鉴别",),
        disease_domains=("过敏性肺炎",),
        special_scenarios=("常规",),
        population="成人",
        region_scope="国际",
        evidence_level="循证临床指南",
        publication_year=2021,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-056",
        document_name="056_1-s2.0-S0012369221006863-main.pdf",
        content="Fibrotic HP may present without marked BAL lymphocytosis.",
        similarity=0.81,
        meta=meta,
    )
    return RetrievalResult(
        query="hypersensitivity pneumonitis BAL lymphocytosis",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )


def _sample_pulmonology_view(*, age: str | None = "47岁") -> PulmonologyView:
    case_views = build_case_views(make_case_input("case_16"))
    view = case_views.pulmonology_view
    return view.model_copy(
        update={
            "base_anchors": BaseAnchors(age=age, sex="男"),
        }
    )


def _opinion_payload(
    *,
    case_id: str = "wrong_case",
    specialty: str = "pulmonology",
    chunk_id: str = "chk-hp-01",
    include_citation: bool = True,
) -> dict[str, Any]:
    citations = (
        [
            {
                "chunk_id": chunk_id,
                "document_name": "056_1-s2.0-S0012369221006863-main.pdf",
                "key_point": "纤维化型 HP 的 BALF 淋巴细胞正常不能排除该病。",
            }
        ]
        if include_citation
        else []
    )
    return {
        "case_id": case_id,
        "specialty": specialty,
        "clinical_summary": "肺功能示弥散重度减退，需排查继发暴露、隐匿 CTD 与纤维化性 ILD。",
        "objective_findings": [
            {
                "dimension": "呼吸生理、BALF 与既往治疗反应硬约束",
                "finding": "DLCO 占预计值 33.8%，显著低于 FVC 94.8%。",
                "supporting_fact_ids": ["S1"],
                "cited_chunk_ids": [chunk_id] if include_citation else [],
            }
        ],
        "differential_diagnoses": [
            {
                "diagnosis": "过敏性肺炎（待排除）",
                "supporting_fact_ids": ["S1"],
                "against_or_limiting_points": ["未见明确抗原暴露记录"],
                "cross_specialty_dependencies": ["需影像评估小叶中心结节或马赛克衰减"],
                "rationale": "中年不吸烟女性弥散重度受损，需系统排查外源暴露及隐匿 CTD。",
            }
        ],
        "evidence_gaps": [
            {
                "item": "职业与环境有机抗原暴露史及 BALF 细胞分类",
                "reason_needed": "用于区分过敏性肺炎与特发性或 CTD 相关病变。",
                "is_pending": False,
            }
        ],
        "cross_specialty_queries": [
            {
                "target_specialty": "radiology",
                "question": "请核查是否存在小叶中心结节、马赛克衰减或肺动脉主干增宽。",
                "clinical_context": "FVC 94.8% 而 DLCO 33.8% 不成比例下降。",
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

    agent_dir = Path(__file__).resolve().parents[1] / "agents" / "pulmonology_agent"
    assert not (agent_dir / "prompt.md").exists()

    prompts_dir = agent_dir / "prompts"
    parts = [
        (prompts_dir / name).read_text(encoding="utf-8").strip()
        for name in ("clinical_reasoning.md", "rag_tool.md", "initial_review.md")
    ]
    assert all(parts)

    system_prompt = build_system_prompt()
    assert system_prompt == "\n\n".join([shared, *parts])


def test_tool_schema_physically_excludes_rheumatology_domain() -> None:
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
    result = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )
    assert isinstance(result.opinion, SpecialistOpinion)
    assert len(seen_schemas) == 1

    schema = seen_schemas[0]
    assert "disease_domains" in schema.get("required", [])
    schema_text = str(schema)
    assert "风湿免疫相关ILD" not in schema_text
    for allowed_domain in (
        "通用ILD",
        "间质性肺异常(ILA)",
        "纤维化性ILD与IPF/PPF",
        "过敏性肺炎",
        "结节病",
        "其他特发性间质性肺炎",
        "罕见与遗传性ILD",
        "职业与粉尘相关ILD",
        "药物与放疗相关肺损伤",
        "感染相关ILD",
    ):
        assert allowed_domain in schema_text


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
                            "query": "过敏性肺炎 BALF 淋巴细胞 hypersensitivity pneumonitis",
                            "disease_domains": ["过敏性肺炎"],
                            "clinical_stages": ["诊断与鉴别"],
                        },
                    )
                ]
            )
        defs = info.output_tools[0].parameters_json_schema["$defs"]
        assert defs["GuidelineCitation"]["properties"]["chunk_id"]["enum"] == ["chk-hp-01"]
        assert defs["ObjectiveFinding"]["properties"]["cited_chunk_ids"]["items"]["enum"] == ["chk-hp-01"]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        case_id="tampered_id",
                        specialty="rheumatology",
                        chunk_id="chk-hp-01",
                    ),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-hp-01"))
    view = _sample_pulmonology_view(age="47岁")
    run_result = run_pulmonology_review(
        "case_16",
        view,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    # 强制对齐 case_id 与 specialty
    assert run_result.opinion.case_id == "case_16"
    assert run_result.opinion.specialty == "pulmonology"
    assert len(run_result.retrieval_trace) == 1
    assert run_result.retrieval_trace[0].chunks[0].chunk_id == "chk-hp-01"

    # 验证传给检索器的过滤条件与人群护栏
    assert len(retriever.calls) == 1
    query, filt = retriever.calls[0]
    assert "hypersensitivity pneumonitis" in query
    assert filt is not None
    assert filt.disease_domains == ["过敏性肺炎"]
    assert filt.clinical_stages == ["诊断与鉴别"]
    assert filt.population_group == "adult"
    assert filt.allowed_domains is not None
    assert "风湿免疫相关ILD" not in filt.allowed_domains
    assert len(filt.allowed_domains) == 10

    # 验证非对称临床隔离：共享完整脱敏临床与化验记录，不含身份隐私与病理/CT
    prompt_text = captured_user_prompts[0]
    assert decode_clinical_record(prompt_text.split("\n\n", 1)[1]) == view.model_dump(mode="json")
    assert "case_16" in prompt_text
    assert "无吸烟史" in prompt_text
    assert "MPO阳性" in prompt_text
    assert "白元占" not in prompt_text
    assert "05440934" not in prompt_text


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
                            "query": "过敏性肺炎诊断",
                            "disease_domains": ["过敏性肺炎"],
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
    run_result = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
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
                        "query": "IPF diagnosis",
                        "disease_domains": ["纤维化性ILD与IPF/PPF"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    with pytest.raises(UsageLimitExceeded):
        run_pulmonology_review(
            "case_16",
            _sample_pulmonology_view(),
            model=FunctionModel(keep_searching),
            config=LLMParams(max_steps=2),
            retriever=retriever,
        )
    assert len(retriever.calls) == 2


def test_infer_population_group_and_forwards_pediatric_guard() -> None:
    assert infer_population_group("67 岁") == "adult"
    assert infer_population_group("18岁") == "adult"
    assert infer_population_group(None) is None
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
                            "query": "儿童 ILD",
                            "disease_domains": ["通用ILD"],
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
        query="儿童 ILD",
        chunks=[],
        applied_stage="empty_catalog",
        matched_document_count=0,
        note="当前知识库未覆盖儿科指南证据，无法判断；严禁拿成人指南兜底。",
    )
    retriever = _StubRetriever(empty_pediatric)
    run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(age="12岁"),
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
                        "query": "IPF",
                        "disease_domains": ["纤维化性ILD与IPF/PPF"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(error=RuntimeError("RAGFlow unavailable"))
    with pytest.raises(RuntimeError, match="RAGFlow unavailable"):
        run_pulmonology_review(
            "case_16",
            _sample_pulmonology_view(),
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
                        args={"query": "肺功能弥散下降", "disease_domains": []},
                    )
                ]
            )
        if calls["count"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={"query": "肺功能弥散下降", "disease_domains": ["通用ILD"]},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(chunk_id="chk-hp-01"),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-hp-01"))
    run_result = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert calls["count"] == 3
    assert len(retriever.calls) == 1
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].disease_domains == ["通用ILD"]
    assert run_result.opinion.cited_guidelines[0].chunk_id == "chk-hp-01"


def test_pulmonology_recheck_isolation_prior_citations_and_retry() -> None:
    captured_prompts: list[str] = []
    attempts = 0
    prior_opinion = SpecialistOpinion.model_validate(_opinion_payload(chunk_id="chk-hp-01"))
    prior_retrieval = [_make_retrieval_result("chk-hp-01")]
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="pulmonology",
            question="请核查病历是否记录鸟类、发霉环境或粉尘暴露史。",
            objective_context="胸部 CT 见上肺分布倾向及气体陷闭征象。",
            source_specialties=["radiology"],
        )
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        captured_prompts.append(_collect_user_prompt(messages))
        if attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [],
                            "updated_opinion": _opinion_payload(chunk_id="chk-hp-01"),
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "pulmonology",
                                "status": "not_recorded",
                                "answer": "手头呼吸科病历资料确未记录有机抗原或粉尘暴露史。",
                                "supporting_fact_ids": [],
                                "cited_chunk_ids": ["chk-hp-01"],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="wrong", specialty="pathology", chunk_id="chk-hp-01"
                        ),
                    },
                )
            ]
        )

    view = _sample_pulmonology_view()
    recheck_res = run_pulmonology_recheck(
        "case_16",
        view,
        prior_opinion=prior_opinion,
        queries=queries,
        prior_retrieval_trace=prior_retrieval,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result("chk-hp-02")),
    )

    assert attempts == 2
    record = captured_prompts[0].split("clinical_record:\n", 1)[1].split("\n\nprior_opinion:", 1)[0]
    assert decode_clinical_record(record) == view.model_dump(mode="json")
    assert "抗EJ阳性" not in captured_prompts[0]
    assert recheck_res.result.responses[0].status == "not_recorded"
    assert recheck_res.result.updated_opinion.case_id == "case_16"
    assert recheck_res.result.updated_opinion.specialty == "pulmonology"


def test_pulmonology_rejects_fabricated_fact_id_and_mismatched_doc_name() -> None:
    # 1) 真实 chunk_id 但 document_name 不一致时自动对齐权威文件名，不触发重试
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
                        args={"query": "HP BALF", "disease_domains": ["过敏性肺炎"]},
                    )
                ]
            )
        bad_doc = _opinion_payload(chunk_id="chk-hp-01")
        bad_doc["cited_guidelines"][0]["document_name"] = "wrong_guideline.pdf"
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=bad_doc)]
        )

    res_doc = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
        model=FunctionModel(respond_bad_doc),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-hp-01")),
    )
    assert doc_attempts == 2
    assert res_doc.opinion.cited_guidelines[0].document_name == "056_1-s2.0-S0012369221006863-main.pdf"

    # 2) 编造不存在的 fact_id 触发 ModelRetry
    fact_attempts = 0

    def respond_bad_fact(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fact_attempts
        fact_attempts += 1
        if fact_attempts == 1:
            bad_fact = _opinion_payload(include_citation=False)
            bad_fact["objective_findings"][0]["supporting_fact_ids"] = ["P99"]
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

    res_fact = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
        model=FunctionModel(respond_bad_fact),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-hp-01")),
    )
    assert fact_attempts == 2
    assert res_fact.opinion.objective_findings[0].supporting_fact_ids == ["S1"]


def test_specialist_agent_respects_configured_max_retries() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        bad_fact = _opinion_payload(include_citation=False)
        if attempts <= 2:
            bad_fact["objective_findings"][0]["supporting_fact_ids"] = ["P99"]
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=bad_fact)])

    res = run_pulmonology_review(
        "case_16",
        _sample_pulmonology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result("chk-hp-01")),
    )
    assert attempts == 3
    assert res.opinion.objective_findings[0].supporting_fact_ids == ["S1"]


def test_initial_review_offers_only_fact_ids_visible_to_specialty() -> None:
    view = _sample_pulmonology_view()
    allowed = sorted(f.fact_id for f in view.clinical_facts)

    def respond(messages, info):
        defs = info.output_tools[0].parameters_json_schema["$defs"]
        for kind, field in [
            ("ObjectiveFinding", "supporting_fact_ids"),
            ("DifferentialCandidate", "supporting_fact_ids"),
            ("DifferentialCandidate", "opposing_fact_ids"),
        ]:
            assert defs[kind]["properties"][field]["items"]["enum"] == allowed
        return ModelResponse(parts=[
            ToolCallPart("final_result", _opinion_payload(include_citation=False))
        ])

    run_pulmonology_review(
        "case", view, model=FunctionModel(respond), config=LLMParams(max_steps=1),
        retriever=_StubRetriever(),
    )
