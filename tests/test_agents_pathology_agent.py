"""agents/pathology_agent/agent.py：条件激活守门、规约拼接、盲读隔离、工具循环、引用校验与上限控制。"""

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
from agents.pathology_agent import (
    build_system_prompt,
    infer_population_group,
    run_pathology_recheck,
    run_pathology_review,
)
from configs.llm_config import LLMParams
from schemas.case_views import BaseAnchors, ClinicalFact, PathologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tests.factories import decode_clinical_record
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


def _make_retrieval_result(chunk_id: str = "chk-path-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-006",
        document_name="006_间质性肺疾病冷冻肺活检标本病理诊断中国专家共识.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("检查与判读", "诊断与鉴别"),
        disease_domains=("通用ILD",),
        special_scenarios=("常规",),
        population="全人群/未限定",
        region_scope="中国",
        evidence_level="专家共识与建议",
        publication_year=2024,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-006",
        document_name="006_间质性肺疾病冷冻肺活检标本病理诊断中国专家共识.pdf",
        content="评估肺活检标本时应先评价取材部位代表性、肺泡间隔保存度及是否含胸膜下区域。",
        similarity=0.86,
        meta=meta,
    )
    return RetrievalResult(
        query="cryobiopsy specimen adequacy UIP NSIP 病理诊断",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )


def _sample_pathology_view(*, age: str | None = "47岁") -> PathologyView:
    return PathologyView(
        base_anchors=BaseAnchors(age=age, sex="女"),
        pathology_facts=[
            ClinicalFact(
                fact_id="H1",
                content="右肺下叶基底段经支气管肺活检示肺泡间隔增宽伴轻度淋巴细胞浸润及少量机化灶，未见明确肉芽肿或恶性肿瘤细胞",
                polarity="positive",
                source_field="biopsy.biopsy_result",
            ),
            ClinicalFact(
                fact_id="H2",
                content="抗酸染色及六胺银特殊染色已送检待回报",
                polarity="pending",
                source_field="biopsy.biopsy_result",
            ),
        ],
    )


def _opinion_payload(
    *,
    case_id: str = "wrong_case",
    specialty: str = "pathology",
    chunk_id: str = "chk-path-01",
    include_citation: bool = True,
    differentials: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    citations = (
        [
            {
                "chunk_id": chunk_id,
                "document_name": "006_间质性肺疾病冷冻肺活检标本病理诊断中国专家共识.pdf",
                "key_point": "小活检或经支气管肺活检需结合标本代表性审慎判读形态学模式。",
            }
        ]
        if include_citation
        else []
    )
    default_differentials = [
        {
            "diagnosis": "机化性肺炎伴非特异性慢性间质炎症（形态学模式）",
            "supporting_fact_ids": ["H1"],
            "against_or_limiting_points": ["TBLB 小标本取材受限，无法全面评估胸膜下空间异质性。"],
            "cross_specialty_dependencies": ["需影像确认分布范围及呼吸/风湿科明确潜在病因。"],
            "rationale": "小活检仅见局灶机化及轻度淋巴细胞浸润，已排除明显肿瘤与肉芽肿，需结合多学科背景归因。",
        }
    ]
    return {
        "case_id": case_id,
        "specialty": specialty,
        "clinical_summary": "TBLB 标本见肺泡间隔轻度炎症伴局灶机化，未见肿瘤或肉芽肿，受小标本代表性限制不直接定级终诊。",
        "objective_findings": [
            {
                "dimension": "标本代表性与形态学评估",
                "finding": "TBLB 标本量有限，提示非特异性间质炎症伴局灶机化，未见肉芽肿及恶性证据。",
                "supporting_fact_ids": ["H1"],
                "cited_chunk_ids": [chunk_id] if include_citation else [],
            }
        ],
        "differential_diagnoses": (
            default_differentials if differentials is None else differentials
        ),
        "evidence_gaps": [
            {
                "item": "抗酸染色及六胺银特殊染色回报结果",
                "reason_needed": "协助排除特殊病原感染引起的机化或间质炎症反应。",
                "is_pending": True,
                "pending_fact_id": "H2",
            }
        ],
        "cross_specialty_queries": [
            {
                "target_specialty": "radiology",
                "question": "请核查右肺下叶基底段病灶是否为本次主要代表性病变区域，并描述全肺客观影像分布与形态特征。",
                "clinical_context": "TBLB 提示局灶机化与轻度间质炎症，小标本可能存在取样偏差。",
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

    agent_dir = Path(__file__).resolve().parents[1] / "agents" / "pathology_agent"
    assert not (agent_dir / "prompt.md").exists()

    prompts_dir = agent_dir / "prompts"
    parts = [
        (prompts_dir / name).read_text(encoding="utf-8").strip()
        for name in ("clinical_reasoning.md", "rag_tool.md", "initial_review.md")
    ]
    assert all(parts)

    system_prompt = build_system_prompt()
    assert system_prompt == "\n\n".join([shared, *parts])


def test_tool_schema_excludes_ila_and_allows_ten_diagnostic_domains() -> None:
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
    result = run_pathology_review(
        "case_16",
        _sample_pathology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )
    assert isinstance(result.opinion, SpecialistOpinion)
    assert len(seen_schemas) == 1

    schema = seen_schemas[0]
    assert "disease_domains" in schema.get("required", [])
    schema_text = str(schema)
    assert "间质性肺异常(ILA)" not in schema_text
    for allowed_domain in (
        "通用ILD",
        "纤维化性ILD与IPF/PPF",
        "风湿免疫相关ILD",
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
                            "query": "TBLB 冷冻肺活检 标本代表性 cryobiopsy specimen adequacy",
                            "disease_domains": ["通用ILD"],
                            "clinical_stages": ["检查与判读"],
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
                        chunk_id="chk-path-01",
                    ),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-path-01"))
    view = _sample_pathology_view(age="47岁")
    run_result = run_pathology_review(
        "case_16",
        view,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert run_result.opinion.case_id == "case_16"
    assert run_result.opinion.specialty == "pathology"
    assert len(run_result.retrieval_trace) == 1
    assert run_result.retrieval_trace[0].chunks[0].chunk_id == "chk-path-01"

    assert len(retriever.calls) == 1
    query, filt = retriever.calls[0]
    assert "cryobiopsy" in query
    assert filt is not None
    assert filt.disease_domains == ["通用ILD"]
    assert filt.clinical_stages == ["检查与判读"]
    assert filt.population_group == "adult"
    assert filt.allowed_domains is not None
    assert len(filt.allowed_domains) == 10
    assert "间质性肺异常(ILA)" not in filt.allowed_domains
    assert "纤维化性ILD与IPF/PPF" in filt.allowed_domains

    prompt_text = captured_user_prompts[0]
    assert decode_clinical_record(prompt_text.split("\n\n", 1)[1]) == view.model_dump(mode="json")
    assert "case_16" in prompt_text
    assert "右肺下叶基底段经支气管肺活检" in prompt_text
    assert "肺泡间隔增宽伴轻度淋巴细胞浸润" in prompt_text
    assert "DLCO占预计值33.8%" not in prompt_text
    assert "MPO阳性" not in prompt_text
    assert "白元占" not in prompt_text
    assert "05440934" not in prompt_text


def test_unactivated_empty_or_pending_only_view_raises_value_error() -> None:
    empty_view = PathologyView(
        base_anchors=BaseAnchors(age="55岁", sex="男"),
        pathology_facts=[],
    )
    pending_only_view = PathologyView(
        base_anchors=BaseAnchors(age="55岁", sex="男"),
        pathology_facts=[
            ClinicalFact(
                fact_id="H1",
                content="冷冻肺活检组织送检常规病理，结果待回报",
                polarity="pending",
                source_field="biopsy.biopsy_result",
            )
        ],
    )

    def should_not_be_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Model should not be invoked when pathology_facts has no reported record")

    retriever = _StubRetriever(_make_retrieval_result())
    for bad_view in (empty_view, pending_only_view):
        with pytest.raises(ValueError, match="不应被激活"):
            run_pathology_review(
                "case_unactivated",
                bad_view,
                model=FunctionModel(should_not_be_called),
                config=LLMParams(max_steps=4),
                retriever=retriever,
            )
    assert retriever.calls == []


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
                            "query": "肺活检 病理诊断",
                            "disease_domains": ["通用ILD"],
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
    run_result = run_pathology_review(
        "case_16",
        _sample_pathology_view(),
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
                        "query": "UIP histopathology criteria",
                        "disease_domains": ["纤维化性ILD与IPF/PPF"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    with pytest.raises(UsageLimitExceeded):
        run_pathology_review(
            "case_16",
            _sample_pathology_view(),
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
                            "query": "儿童 ILD 病理",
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
        query="儿童 ILD 病理",
        chunks=[],
        applied_stage="empty_catalog",
        matched_document_count=0,
        note="当前知识库未覆盖儿科指南证据，无法判断；严禁拿成人指南兜底。",
    )
    retriever = _StubRetriever(empty_pediatric)
    run_pathology_review(
        "case_16",
        _sample_pathology_view(age="12岁"),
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
                        "query": "fibrotic HP pathology",
                        "disease_domains": ["过敏性肺炎"],
                    },
                )
            ]
        )

    retriever = _StubRetriever(error=RuntimeError("RAGFlow unavailable"))
    with pytest.raises(RuntimeError, match="RAGFlow unavailable"):
        run_pathology_review(
            "case_16",
            _sample_pathology_view(),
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
                        args={"query": "冷冻肺活检病理", "disease_domains": []},
                    )
                ]
            )
        if calls["count"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={"query": "冷冻肺活检病理", "disease_domains": ["通用ILD"]},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(chunk_id="chk-path-01"),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result("chk-path-01"))
    run_result = run_pathology_review(
        "case_16",
        _sample_pathology_view(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
    )

    assert calls["count"] == 3
    assert len(retriever.calls) == 1
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].disease_domains == ["通用ILD"]
    assert run_result.opinion.cited_guidelines[0].chunk_id == "chk-path-01"


def test_limited_specimen_allows_empty_differentials_and_pending_gaps() -> None:
    limited_view = PathologyView(
        base_anchors=BaseAnchors(age="64岁", sex="男"),
        pathology_facts=[
            ClinicalFact(
                fact_id="H1",
                content="TBLB 组织量极少，仅见支气管黏膜及少量肺泡壁轻度非特异性慢性炎，未见代表性肺间质结构",
                polarity="positive",
                source_field="biopsy.biopsy_result",
            ),
            ClinicalFact(
                fact_id="H2",
                content="真菌特殊染色已送检待回报",
                polarity="pending",
                source_field="biopsy.biopsy_result",
            ),
        ],
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        case_id="case_limited",
                        include_citation=False,
                        differentials=[],
                    ),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    run_result = run_pathology_review(
        "case_limited",
        limited_view,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )

    assert run_result.opinion.case_id == "case_limited"
    assert run_result.opinion.specialty == "pathology"
    assert run_result.opinion.differential_diagnoses == []
    assert run_result.opinion.evidence_gaps[0].is_pending is True


def test_pathology_recheck_enforces_reported_pathology_guard() -> None:
    prior_opinion = SpecialistOpinion.model_validate(_opinion_payload(chunk_id="chk-path-01"))
    prior_retrieval = [_make_retrieval_result("chk-path-01")]
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="pathology",
            question="请核查标本中是否见成纤维细胞灶或肉芽肿。",
            objective_context="呼吸科提示需区分慢性过敏性肺炎与 UIP。",
            source_specialties=["pulmonology"],
        )
    ]

    pending_only = PathologyView(
        base_anchors=BaseAnchors(age="60岁"),
        pathology_facts=[
            ClinicalFact(
                fact_id="H1",
                content="肺组织病理待回报",
                polarity="pending",
                source_field="biopsy.biopsy_result",
            )
        ],
    )
    with pytest.raises(ValueError, match="不应被激活"):
        run_pathology_recheck(
            "case_pending",
            pending_only,
            prior_opinion=prior_opinion,
            queries=queries,
            model=FunctionModel(lambda m, i: ModelResponse(parts=[])),
            config=LLMParams(max_steps=2),
        )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "pathology",
                                "status": "excluded",
                                "answer": "标本中未见成纤维细胞灶或肉芽肿形成。",
                                "supporting_fact_ids": ["H1"],
                                "cited_chunk_ids": ["chk-path-01"],
                            }
                        ],
                        "updated_opinion": _opinion_payload(chunk_id="chk-path-01"),
                    },
                )
            ]
        )

    recheck_res = run_pathology_recheck(
        "case_16",
        _sample_pathology_view(),
        prior_opinion=prior_opinion,
        queries=queries,
        prior_retrieval_trace=prior_retrieval,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=_StubRetriever(_make_retrieval_result("chk-path-02")),
    )
    assert recheck_res.result.responses[0].status == "excluded"
    assert recheck_res.result.updated_opinion.case_id == "case_16"
    assert recheck_res.result.updated_opinion.specialty == "pathology"


def test_pathology_rejects_fabricated_fact_id_and_mismatched_doc_name() -> None:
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
                        args={"query": "cryobiopsy", "disease_domains": ["通用ILD"]},
                    )
                ]
            )
        bad_doc = _opinion_payload(chunk_id="chk-path-01")
        bad_doc["cited_guidelines"][0]["document_name"] = "wrong.pdf"
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=bad_doc)]
        )

    res_doc = run_pathology_review(
        "case_16",
        _sample_pathology_view(),
        model=FunctionModel(respond_bad_doc),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-path-01")),
    )
    assert doc_attempts == 2
    assert res_doc.opinion.cited_guidelines[0].document_name == "006_间质性肺疾病冷冻肺活检标本病理诊断中国专家共识.pdf"

    fact_attempts = 0

    def respond_bad_fact(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal fact_attempts
        fact_attempts += 1
        if fact_attempts == 1:
            bad_fact = _opinion_payload(include_citation=False)
            bad_fact["objective_findings"][0]["supporting_fact_ids"] = ["H99"]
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

    res_fact = run_pathology_review(
        "case_16",
        _sample_pathology_view(),
        model=FunctionModel(respond_bad_fact),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-path-01")),
    )
    assert fact_attempts == 2
    assert res_doc.opinion.cited_guidelines[0].chunk_id == "chk-path-01"
    assert res_fact.opinion.objective_findings[0].supporting_fact_ids == ["H1"]


def test_pathology_requires_pending_source_even_for_free_text():
    view = _sample_pathology_view()
    view.pathology_facts = view.pathology_facts[:1]
    count = 0

    def respond(messages, info):
        nonlocal count
        count += 1
        update = _opinion_payload(include_citation=False) if count == 1 else {}
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "responses": [{
                "query_id": "Q1", "target_specialty": "pathology", "status": "not_recorded",
                "answer": "已安排追加染色。" if count == 2 else "书面报告未载追加染色。",
                "supporting_fact_ids": ["H1"],
            }], "updated_opinion": update,
        })])

    result = run_pathology_recheck(
        "03", view,
        prior_opinion=SpecialistOpinion(case_id="03", specialty="pathology", clinical_summary="仅有书面报告。"),
        queries=[TargetedQuery(query_id="Q1", target_specialty="pathology", question="报告是否记录追加染色？")],
        model=FunctionModel(respond), config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert count == 3
    assert result.result.responses[0].answer == "书面报告未载追加染色。"
    assert not result.result.updated_opinion.evidence_gaps
