"""agents/radiology_agent/agent.py：规约拼接、盲读隔离、CT 追问、RAG 护栏、防编造校验与异常透传。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import UsageLimitExceeded, UsageLimits
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import load_shared_mental_model
from agents.radiology_agent import (
    build_system_prompt,
    infer_population_group,
    run_radiology_recheck,
    run_radiology_review,
)
from configs.llm_config import LLMParams
from schemas.case_views import BaseAnchors, ClinicalFact, RadiologyView
from schemas.mdd_state import TargetedQuery
from schemas.specialist_opinion import SpecialistOpinion
from tools.ct_quant import (
    CTQuantRecord,
    EsophagusMetrics,
    EsophagusSegmentMetrics,
    LungLobeMetrics,
    LungMetrics,
    VesselMetrics,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import CTSeriesInfo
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


class _StubCTSession:
    def __init__(
        self,
        *,
        overview_text: str = "Subpleural and basal predominant reticulation with traction bronchiectasis.",
        probe_texts: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._series_info = CTSeriesInfo(
            label="轴位 · 肺窗",
            thickness="1.0",
            patient_key=("P001", ""),
            patient_name="HIDDEN_PATIENT_NAME",
            study_uid="1.2.3.4",
            study_date="2026-10-01",
            kernel="LUNG",
            frames=320,
            source_path="/secret/path/patient_dir",
        )
        self._overview_text = overview_text
        self._probe_texts = list(probe_texts or ["No clustered thick-walled honeycombing seen."])
        self._error = error
        self._observations: list[CTObservationRecord] = []
        self.asked_questions: list[str] = []

    @property
    def series_info(self) -> CTSeriesInfo:
        return self._series_info

    @property
    def observations(self) -> list[CTObservationRecord]:
        return list(self._observations)

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord:
        if self._error is not None:
            raise self._error
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="overview",
            prompt=prompt or "overview",
            text=self._overview_text,
            cached=False,
            elapsed_s=1.0,
        )
        self._observations.append(rec)
        return rec

    def ask(self, question: str) -> CTObservationRecord:
        self.asked_questions.append(question)
        idx = len(self.asked_questions) - 1
        answer = (
            self._probe_texts[idx]
            if idx < len(self._probe_texts)
            else self._probe_texts[-1]
        )
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="probe",
            prompt=question,
            text=answer,
            cached=False,
            elapsed_s=0.5,
        )
        self._observations.append(rec)
        return rec


def _make_retrieval_result(chunk_id: str = "chk-rad-01") -> RetrievalResult:
    meta = DocumentMeta(
        document_id="doc-009",
        document_name="009_Fibrotic_Interstitial_Lung_Diseases_CARCSTR_Practice_Guidelines_for_HRCT_Diagnosis.pdf",
        doc_role="临床诊疗证据",
        clinical_stages=("检查与判读", "诊断与鉴别"),
        disease_domains=("纤维化性ILD与IPF/PPF",),
        special_scenarios=("常规",),
        population="全人群/未限定",
        region_scope="海外国家或地区",
        evidence_level="循证临床指南",
        publication_year=2026,
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-009",
        document_name=meta.document_name,
        content="Basal and peripheral reticulation with traction bronchiectasis and no honeycombing fits probable UIP.",
        similarity=0.89,
        meta=meta,
    )
    return RetrievalResult(
        query="probable UIP HRCT traction bronchiectasis honeycombing",
        chunks=[chunk],
        applied_stage="strict",
        matched_document_count=1,
        note=None,
    )


def _opinion_payload(
    *,
    case_id: str = "wrong_case",
    specialty: str = "radiology",
    fact_ids: list[str] | None = None,
    chunk_id: str = "chk-rad-01",
    include_citation: bool = True,
    include_differentials: bool = True,
) -> dict[str, Any]:
    resolved_facts = ["CT1"] if fact_ids is None else fact_ids
    differentials = (
        [
            {
                "diagnosis": "可能 UIP 模式（probable UIP pattern）",
                "support_strength": "strong",
                "supporting_fact_ids": resolved_facts,
                "against_or_limiting_points": ["未见明确成簇蜂窝。"],
                "cross_specialty_dependencies": ["需呼吸科与风湿科结合暴露史、自身抗体完成最终病因归类。"],
                "rationale": "双肺基底部外周网格伴牵拉性支气管扩张，无典型蜂窝或提示替代诊断的马赛克/结节。",
            }
        ]
        if include_differentials
        else []
    )
    return {
        "case_id": case_id,
        "specialty": specialty,
        "clinical_summary": "胸部 CT 提示双下肺胸膜下优势纤维化伴牵拉性支气管扩张，呈可能 UIP 影像模式。",
        "reasoning_chain": [
            {
                "dimension": "解剖分布与优势征象",
                "finding": "双下肺及胸膜下网格伴牵拉性支气管扩张。",
                "supporting_fact_ids": resolved_facts,
                "cited_chunk_ids": [chunk_id] if include_citation else [],
            }
        ],
        "differential_diagnoses": differentials,
        "evidence_gaps": [
            {
                "item": "呼气相胸部 CT",
                "reason_needed": "进一步排除微小气体陷闭征象。",
                "is_pending": False,
            }
        ],
        "cross_specialty_queries": [
            {
                "target_specialty": "pulmonology",
                "question": "请核查是否存在禽类/霉菌环境暴露史或长期肺毒性药物史。",
                "clinical_context": "影像呈基底部外周纤维化模式，需临床排除外源性病因。",
            }
        ],
        "cited_guidelines": (
            [
                {
                    "chunk_id": chunk_id,
                    "document_name": "009_Fibrotic_Interstitial_Lung_Diseases_CARCSTR_Practice_Guidelines_for_HRCT_Diagnosis.pdf",
                    "key_point": "基底部外周网格伴牵拉性支气管扩张且无蜂窝支持 probable UIP。",
                }
            ]
            if include_citation
            else []
        ),
    }


def _collect_user_prompt(messages: list[ModelMessage]) -> str:
    parts: list[str] = []
    for msg in messages:
        for part in getattr(msg, "parts", []):
            if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                parts.append(part.content)
    return "\n".join(parts)


def test_system_prompt_composition_with_and_without_ct() -> None:
    shared = load_shared_mental_model()
    prompts_dir = Path(__file__).resolve().parents[1] / "agents" / "radiology_agent" / "prompts"
    clinical = (prompts_dir / "clinical_reasoning.md").read_text(encoding="utf-8").strip()
    ct_tool = (prompts_dir / "ct_tool.md").read_text(encoding="utf-8").strip()
    rag_tool = (prompts_dir / "rag_tool.md").read_text(encoding="utf-8").strip()
    initial = (prompts_dir / "initial_review.md").read_text(encoding="utf-8").strip()

    assert build_system_prompt(has_ct=True) == "\n\n".join(
        [shared, clinical, ct_tool, rag_tool, initial]
    )
    assert build_system_prompt(has_ct=False) == "\n\n".join(
        [shared, clinical, rag_tool, initial]
    )


def test_tool_schema_allows_all_eleven_domains_without_initial_ct_probes() -> None:
    seen_tools: dict[str, dict[str, Any]] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for tool in info.function_tools:
            seen_tools[tool.name] = tool.parameters_json_schema
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(include_citation=False),
                )
            ]
        )

    ct_session = _StubCTSession()
    retriever = _StubRetriever(_make_retrieval_result())
    result = run_radiology_review(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="67岁", sex="男"), hrct_dicom_path="/fake"),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert isinstance(result.opinion, SpecialistOpinion)
    assert "inspect_ct" not in seen_tools
    assert "search_guidelines" in seen_tools

    rag_schema = seen_tools["search_guidelines"]
    assert "disease_domains" in rag_schema.get("required", [])
    schema_text = str(rag_schema)
    for domain in (
        "通用ILD",
        "间质性肺异常(ILA)",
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
        assert domain in schema_text


def test_single_ct_overview_rag_loop_blind_isolation_and_alignment() -> None:
    captured_prompts: list[str] = []
    step = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        captured_prompts.append(_collect_user_prompt(messages))
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_guidelines",
                        args={
                            "query": "probable UIP HRCT traction bronchiectasis",
                            "disease_domains": ["纤维化性ILD与IPF/PPF"],
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        case_id="tampered",
                        specialty="pathology",
                        fact_ids=["CT1"],
                        chunk_id="chk-rad-01",
                    ),
                )
            ]
        )

    ct_session = _StubCTSession()
    retriever = _StubRetriever(_make_retrieval_result("chk-rad-01"))
    run_result = run_radiology_review(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="12岁", sex="男"), hrct_dicom_path="/fake"),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=8),
        retriever=retriever,
        ct_session=ct_session,
    )

    assert run_result.opinion.case_id == "case_03"
    assert run_result.opinion.specialty == "radiology"
    assert [obs.obs_id for obs in run_result.ct_trace] == ["CT1"]
    assert ct_session.asked_questions == []
    assert len(ct_session.observations) == 1
    assert len(run_result.retrieval_trace) == 1
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].population_group == "pediatric"
    assert infer_population_group("12岁") == "pediatric"

    # Blind-read check: patient_name and local path must never leak into user_prompt
    prompt_text = captured_prompts[0]
    assert "HIDDEN_PATIENT_NAME" not in prompt_text
    assert "/secret/path/patient_dir" not in prompt_text
    assert "[CT1]" in prompt_text


def test_validator_rejects_fabricated_ct_id_and_chunk_id() -> None:
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Fabricated CT99 and fabricated chunk_id
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_opinion_payload(fact_ids=["CT99"], chunk_id="fake-chunk"),
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(fact_ids=["CT1"], include_citation=False),
                )
            ]
        )

    ct_session = _StubCTSession()
    retriever = _StubRetriever(_make_retrieval_result())
    result = run_radiology_review(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="67岁"), hrct_dicom_path="/fake"),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=5),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert attempts == 2
    assert result.opinion.reasoning_chain[0].supporting_fact_ids == ["CT1"]


def test_missing_hrct_runs_without_inspect_ct_and_rejects_ct_ids() -> None:
    seen_tools: list[str] = []
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        seen_tools[:] = [t.name for t in info.function_tools]
        if attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_opinion_payload(
                            fact_ids=["CT1"],
                            include_citation=False,
                            include_differentials=False,
                        ),
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        fact_ids=[],
                        include_citation=False,
                        include_differentials=False,
                    ),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    result = run_radiology_review(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="67岁", sex="男"), hrct_dicom_path=None),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4),
        retriever=retriever,
    )
    assert attempts == 2
    assert "inspect_ct" not in seen_tools
    assert "search_guidelines" in seen_tools
    assert result.ct_trace == []
    assert result.series is None
    assert result.opinion.differential_diagnoses == []
    assert result.opinion.specialty == "radiology"


def test_max_steps_and_errors_propagate_without_swallowing() -> None:
    def loop_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="search_guidelines",
                    args={"query": "HRCT", "disease_domains": ["通用ILD"]},
                )
            ]
        )

    with pytest.raises(UsageLimitExceeded):
        run_radiology_review(
            "case_03",
            RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path="/fake"),
            model=FunctionModel(loop_tool),
            config=LLMParams(max_steps=1),
            retriever=_StubRetriever(_make_retrieval_result()),
            ct_session=_StubCTSession(),
        )

    with pytest.raises(RuntimeError, match="CT backend failure"):
        run_radiology_review(
            "case_03",
            RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path="/fake"),
            model=FunctionModel(loop_tool),
            config=LLMParams(max_steps=4),
            retriever=_StubRetriever(_make_retrieval_result()),
            ct_session=_StubCTSession(error=RuntimeError("CT backend failure")),
        )


def test_radiology_recheck_pass2_reuses_ct_session_and_validates_queries() -> None:
    ct_session = _StubCTSession(probe_texts=["Mild air trapping and mosaic attenuation in upper lobes."])
    prior_ct = [ct_session.read_overview()]
    prior_retrieval = [_make_retrieval_result("chk-rad-01")]
    prior_opinion = SpecialistOpinion.model_validate(
        _opinion_payload(case_id="case_03", chunk_id="chk-rad-01", fact_ids=["CT1"])
    )
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            question="请核查上叶是否存在马赛克衰减或小叶中心结节。",
            objective_context="呼吸科提示存在吸气相与呼气相通气不均疑点。",
            source_specialties=["pulmonology"],
        )
    ]

    attempts = 0
    probe_limit_seen = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts, probe_limit_seen
        attempts += 1
        probe_limit_seen = any(
            isinstance(part, ToolReturnPart) and "已达到本轮影像追问上限" in str(part.content)
            for msg in messages
            for part in getattr(msg, "parts", [])
        )
        if attempts <= 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="inspect_ct",
                        args={"question": "Check upper lobes for mosaic attenuation or centrilobular nodules."},
                    )
                ]
            )
        # 故意先漏答 Q1 触发 ModelRetry
        if attempts == 3:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [],
                            "updated_opinion": _opinion_payload(
                                case_id="case_03", chunk_id="chk-rad-01", fact_ids=["CT1", "CT2"]
                            ),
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
                                "status": "confirmed",
                                "answer": "CT2 见上叶轻度马赛克衰减及气体陷闭征象。",
                                "supporting_fact_ids": ["CT2"],
                                "cited_chunk_ids": ["chk-rad-01"],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="wrong_id", chunk_id="chk-rad-01", fact_ids=["CT1", "CT2"]
                        ),
                    },
                )
            ]
        )

    recheck_res = run_radiology_recheck(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path="/fake"),
        prior_opinion=prior_opinion,
        prior_ct_trace=prior_ct,
        queries=queries,
        prior_retrieval_trace=prior_retrieval,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=_StubRetriever(_make_retrieval_result("chk-rad-new")),
        ct_session=ct_session,
        max_ct_probes=1,
    )

    assert attempts == 4
    assert probe_limit_seen
    assert len(ct_session.asked_questions) == 1
    assert len(recheck_res.ct_trace) == 1
    assert recheck_res.ct_trace[0].obs_id == "CT2"
    assert recheck_res.result.responses[0].target_specialty == "radiology"
    assert recheck_res.result.updated_opinion.case_id == "case_03"
    assert recheck_res.result.updated_opinion.specialty == "radiology"

    with pytest.raises(ValueError, match="有效 CT 会话"):
        run_radiology_recheck(
            "case_03",
            RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path=None),
            prior_opinion=prior_opinion,
            prior_ct_trace=[],
            queries=queries,
            model=FunctionModel(respond),
            config=LLMParams(max_steps=4),
            retriever=_StubRetriever(_make_retrieval_result()),
        )


def test_prior_imaging_facts_blind_read_order_prompt_injection_and_id_validation() -> None:
    prior_fact = ClinicalFact(
        fact_id="I1",
        content="2023-05 外院胸部CT：双下肺胸膜下网格影，未见磨玻璃影",
        polarity="positive",
        source_quote="2023-05 外院胸部CT示双下肺胸膜下网格影，未见磨玻璃影",
    )
    view = RadiologyView(
        base_anchors=BaseAnchors(age="67岁", sex="男"),
        hrct_dicom_path="/fake",
        prior_imaging_facts=[prior_fact],
    )

    overview_prompt = (
        Path(__file__).resolve().parents[1] / "agents" / "radiology_agent" / "prompts" / "ct_overview.md"
    ).read_text(encoding="utf-8").strip()
    overview_calls: list[str | None] = []

    class _TrackingCTSession(_StubCTSession):
        def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord:
            overview_calls.append(prompt)
            return super().read_overview(prompt=prompt)

    ct_session = _TrackingCTSession()
    captured_prompts: list[str] = []
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        captured_prompts.append(_collect_user_prompt(messages))
        if attempts == 1:
            # 确认调用 agent 时已完成盲看 CT1，再尝试引用伪造编号 I99 触发 ModelRetry
            assert overview_calls == [overview_prompt]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_opinion_payload(fact_ids=["CT1", "I99"], include_citation=False),
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(fact_ids=["CT1", "I1"], include_citation=False),
                )
            ]
        )

    retriever = _StubRetriever(_make_retrieval_result())
    pass1 = run_radiology_review(
        "case_03",
        view,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=6),
        retriever=retriever,
        ct_session=ct_session,
    )

    assert attempts == 2
    assert overview_calls == [overview_prompt]
    assert "I1" in captured_prompts[0]
    assert "2023-05 外院胸部CT" in captured_prompts[0]
    assert pass1.opinion.reasoning_chain[0].supporting_fact_ids == ["CT1", "I1"]

    # Pass 2 同样注入 prior_imaging_facts，且允许 responses 与 updated_opinion 引用真实 I1
    recheck_prompts: list[str] = []
    recheck_attempts = 0
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            question="请结合既往记录核对本次是否出现网格外磨玻璃影。",
            objective_context="呼吸科提示患者有2023-05外院CT基线记录。",
            source_specialties=["pulmonology"],
        )
    ]

    def respond_recheck(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal recheck_attempts
        recheck_attempts += 1
        recheck_prompts.append(_collect_user_prompt(messages))
        has_probe = any(
            isinstance(part, ToolReturnPart)
            and "[CT" in str(part.content)
            for msg in messages
            for part in getattr(msg, "parts", [])
        )
        if recheck_attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="inspect_ct",
                        args={"question": "Any new ground-glass opacity beyond fibrotic areas?"},
                    )
                ]
            )
        if recheck_attempts == 2:
            assert has_probe
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": "radiology",
                                    "status": "confirmed",
                                    "answer": "对比 I99 无效测试。",
                                    "supporting_fact_ids": ["I99"],
                                    "cited_chunk_ids": [],
                                }
                            ],
                            "updated_opinion": _opinion_payload(
                                case_id="case_03", fact_ids=["CT1", "I1"], include_citation=False
                            ),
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
                                "target_specialty": "radiology",
                                "status": "confirmed",
                                "answer": "结合 2023-05 记录（I1）与本次 Pass 2 复核 CT2，新增磨玻璃影线索需进一步随访。",
                                "supporting_fact_ids": ["CT2", "I1"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", fact_ids=["CT1", "CT2", "I1"], include_citation=False
                        ),
                    },
                )
            ]
        )

    recheck_res = run_radiology_recheck(
        "case_03",
        view,
        prior_opinion=pass1.opinion,
        prior_ct_trace=pass1.ct_trace,
        queries=queries,
        prior_retrieval_trace=pass1.retrieval_trace,
        model=FunctionModel(respond_recheck),
        config=LLMParams(max_steps=6),
        retriever=retriever,
        ct_session=ct_session,
    )

    assert recheck_attempts == 3
    assert "I1" in recheck_prompts[0]
    assert "2023-05 外院胸部CT" in recheck_prompts[0]
    assert recheck_res.result.responses[0].supporting_fact_ids == ["CT2", "I1"]
    assert recheck_res.result.updated_opinion.reasoning_chain[0].supporting_fact_ids == ["CT1", "CT2", "I1"]


def test_radiology_pass2_plan_a_requires_new_probe_for_ct_confirm_but_allows_prior_or_limited() -> None:
    prior_fact = ClinicalFact(
        fact_id="I1",
        content="2023-05 外院胸部CT：双侧胸膜斑",
        polarity="positive",
        source_quote="2023-05 外院胸部CT见胸膜斑",
    )
    view = RadiologyView(
        base_anchors=BaseAnchors(age="67岁", sex="男"),
        hrct_dicom_path="/fake",
        prior_imaging_facts=[prior_fact],
    )
    ct_session = _StubCTSession(probe_texts=["Centrilobular nodules absent in upper lobes."])
    prior_ct = [ct_session.read_overview()]
    prior_opinion = SpecialistOpinion.model_validate(
        _opinion_payload(case_id="case_03", fact_ids=["CT1"], include_citation=False)
    )
    retriever = _StubRetriever(_make_retrieval_result("chk-rad-01"))

    # 1) 仅引用 CT1 给出 confirmed → 被拦截，必须调 inspect_ct 后引用 CT2 才放行
    attempts = 0
    q_ct = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            question="请核查上叶是否存在小叶中心结节。",
            source_specialties=["pulmonology"],
        )
    ]

    def respond_ct(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": "radiology",
                                    "status": "confirmed",
                                    "answer": "直接引用 CT1 确认。",
                                    "supporting_fact_ids": ["CT1"],
                                    "cited_chunk_ids": [],
                                }
                            ],
                            "updated_opinion": _opinion_payload(
                                case_id="case_03", fact_ids=["CT1"], include_citation=False
                            ),
                        },
                    )
                ]
            )
        if attempts == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="inspect_ct",
                        args={"question": "Any centrilobular nodules in upper lobes?"},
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
                                "target_specialty": "radiology",
                                "status": "excluded",
                                "answer": "CT2 未见小叶中心结节。",
                                "supporting_fact_ids": ["CT2"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", fact_ids=["CT1", "CT2"], include_citation=False
                        ),
                    },
                )
            ]
        )

    res_ct = run_radiology_recheck(
        "case_03",
        view,
        prior_opinion=prior_opinion,
        prior_ct_trace=prior_ct,
        queries=q_ct,
        model=FunctionModel(respond_ct),
        config=LLMParams(max_steps=6),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert attempts == 3
    assert [r.obs_id for r in res_ct.ct_trace] == ["CT2"]

    # 2) 纯核对既往历史影像 I1 或返回 limited_by_exam，不强制调 inspect_ct
    q_prior_and_limit = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            question="请核对既往影像是否记录过胸膜斑。",
            source_specialties=["pulmonology"],
        ),
        TargetedQuery(
            query_id="Q2",
            target_specialty="radiology",
            question="请核查呼气相是否见气体陷闭。",
            source_specialties=["pulmonology"],
        ),
    ]

    def respond_no_probe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "status": "confirmed",
                                "answer": "既往外院记录明确提及双侧胸膜斑（I1）。",
                                "supporting_fact_ids": ["I1"],
                                "cited_chunk_ids": [],
                            },
                            {
                                "query_id": "Q2",
                                "target_specialty": "radiology",
                                "status": "limited_by_exam",
                                "answer": "仅见吸气相序列，缺呼气相无法评估气体陷闭。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            },
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", fact_ids=["CT1", "I1"], include_citation=False
                        ),
                    },
                )
            ]
        )

    res_no_probe = run_radiology_recheck(
        "case_03",
        view,
        prior_opinion=prior_opinion,
        prior_ct_trace=prior_ct,
        queries=q_prior_and_limit,
        model=FunctionModel(respond_no_probe),
        config=LLMParams(max_steps=4),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert res_no_probe.ct_trace == []
    assert res_no_probe.result.responses[0].status == "confirmed"
    assert res_no_probe.result.responses[1].status == "limited_by_exam"


def _make_quant_record() -> CTQuantRecord:
    return CTQuantRecord(
        obs_id="Q1",
        spacing_mm=(0.88, 0.88, 1.0),
        shape_xyz=(512, 512, 329),
        lung=LungMetrics(
            total_volume_ml=4066.0,
            right_volume_ml=2182.6,
            left_volume_ml=1883.4,
            lower_lobes_volume_ml=994.7,
            lower_lobes_ratio_pct=24.5,
            lobes=[
                LungLobeMetrics(
                    lobe="lung_upper_lobe_right",
                    lobe_zh="右上叶",
                    volume_ml=1380.9,
                    mean_hu=-811.3,
                    emphysema_pct=0.13,
                    high_attenuation_pct=10.99,
                ),
                LungLobeMetrics(
                    lobe="lung_lower_lobe_right",
                    lobe_zh="右下叶",
                    volume_ml=503.0,
                    mean_hu=-636.6,
                    emphysema_pct=0.4,
                    high_attenuation_pct=41.11,
                ),
            ],
        ),
        vessels=VesselMetrics(
            mpa_diameter_3d_mm=31.8,
            mpa_diameter_2d_mm=33.0,
            aao_diameter_3d_mm=34.7,
            aao_diameter_2d_mm=34.7,
            pa_ao_ratio_3d=0.92,
            pa_ao_ratio_2d=0.95,
            slice_z=197,
            mpa_center_xy=(223.0, 238.0),
            aao_center_xy=(240.0, 290.0),
        ),
        esophagus=EsophagusMetrics(
            upper_mid=EsophagusSegmentMetrics(
                inscribed_median_mm=9.5,
                inscribed_p90_mm=12.0,
                inscribed_max_mm=15.2,
                equiv_max_mm=18.8,
                max_slice_z=210,
                max_center_xy=(250.0, 210.0),
            ),
            lower_third=EsophagusSegmentMetrics(
                inscribed_median_mm=15.2,
                inscribed_p90_mm=20.1,
                inscribed_max_mm=23.0,
                equiv_max_mm=29.0,
                max_slice_z=75,
                max_center_xy=(252.0, 205.0),
            ),
        ),
    )


def test_quant_q1_injected_and_pass2_can_answer_pure_quant_query() -> None:
    quant = _make_quant_record()
    captured_prompts: list[str] = []

    def respond_initial(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        captured_prompts.append(
            " ".join(
                str(part.content)
                for msg in messages
                for part in msg.parts
                if isinstance(part, UserPromptPart)
            )
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_payload(
                        case_id="case_03", fact_ids=["CT1", "Q1"], include_citation=False
                    ),
                )
            ]
        )

    ct_session = _StubCTSession()
    retriever = _StubRetriever(_make_retrieval_result())
    view = RadiologyView(base_anchors=BaseAnchors(age="71岁", sex="男"), hrct_dicom_path="/fake")

    run_res = run_radiology_review(
        "case_03",
        view,
        model=FunctionModel(respond_initial),
        config=LLMParams(max_steps=4),
        retriever=retriever,
        ct_session=ct_session,
        quant_record=quant,
    )
    assert run_res.ct_quant is quant
    assert "31.8 mm" in captured_prompts[0]
    assert "[Q1]" in captured_prompts[0]
    assert "Q1" in run_res.opinion.reasoning_chain[0].supporting_fact_ids

    # Pass 2 针对纯定量问题的核查可直接凭 Q1 作答，无需强制重查 inspect_ct
    q_quant = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            question="请核实主肺动脉直径与 PA/Ao 比值。",
            source_specialties=["pulmonology"],
        )
    ]

    def respond_recheck(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "status": "confirmed",
                                "answer": "定量测量显示主肺动脉31.8mm，升主动脉34.7mm，PA/Ao为0.92。",
                                "supporting_fact_ids": ["Q1"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", fact_ids=["CT1", "Q1"], include_citation=False
                        ),
                    },
                )
            ]
        )

    recheck_res = run_radiology_recheck(
        "case_03",
        view,
        prior_opinion=run_res.opinion,
        prior_ct_trace=run_res.ct_trace,
        queries=q_quant,
        quant_record=quant,
        model=FunctionModel(respond_recheck),
        config=LLMParams(max_steps=4),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert recheck_res.ct_trace == []
    assert recheck_res.result.responses[0].supporting_fact_ids == ["Q1"]


def test_demo_markdown_renders_quant_table_qc_images_and_followup_probe_cap(
    tmp_path: Path,
) -> None:
    from agents.radiology_agent.agent import RadiologyRunResult
    from agents.radiology_agent.demo import (
        DemoFollowupDeps,
        _build_followup_agent,
        _save_demo_artifacts,
        format_demo_markdown,
    )

    quant = _make_quant_record()
    src_vessels = tmp_path / "src_vessels.png"
    src_esoph = tmp_path / "src_esoph.png"
    src_vessels.write_bytes(b"PNG_V")
    src_esoph.write_bytes(b"PNG_E")
    quant = quant.model_copy(
        update={
            "qc_images": quant.qc_images.model_copy(
                update={
                    "vessels_png": str(src_vessels),
                    "esophagus_png": str(src_esoph),
                }
            )
        }
    )

    ct_session = _StubCTSession()
    ct_rec = ct_session.read_overview()
    run_result = RadiologyRunResult(
        opinion=SpecialistOpinion.model_validate(
            _opinion_payload(case_id="case_03", fact_ids=["CT1", "Q1"], include_citation=False)
        ),
        series=ct_session.series_info,
        ct_trace=[ct_rec],
        ct_quant=quant,
    )
    md = format_demo_markdown(
        run_result,
        patient_label="CHEN QUAN ZHONG",
        qa_turns=[("主肺动脉宽不宽？", "PA/Ao为0.92，临界。")],
        qc_image_relpaths={"vessels": "qc_vessels.png", "esophagus": "qc_esophagus.png"},
    )
    assert "三维 CT 定量测量清单（Q1）" in md
    assert "31.8 mm" in md
    assert "![大血管定量测量质控图](qc_vessels.png)" in md
    assert "![胸段食管定量测量质控图](qc_esophagus.png)" in md

    out_dir = tmp_path / "demo_out"
    report_path = _save_demo_artifacts(
        out_dir,
        run_result,
        patient_label="CHEN QUAN ZHONG",
        qa_turns=[],
        retrieval_trace=[],
    )
    assert report_path.is_file()
    assert (out_dir / "qc_vessels.png").is_file()
    assert (out_dir / "qc_esophagus.png").is_file()

    # 验证单轮追问 5 次上限拦截
    probe_call_count = 0

    def greedy_followup_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal probe_call_count
        del info
        has_limit_retry = any(
            isinstance(part, ToolReturnPart) and "已达到本轮现场追问三维复核上限" in str(part.content)
            for msg in messages
            for part in msg.parts
        )
        if has_limit_retry:
            from pydantic_ai.messages import TextPart

            return ModelResponse(parts=[TextPart(content="已完成5次上限内复核并总结。")])
        probe_call_count += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="inspect_ct",
                    args={"question": f"Check region {probe_call_count}"},
                )
            ]
        )

    followup_agent = _build_followup_agent(FunctionModel(greedy_followup_text))
    deps = DemoFollowupDeps(
        retriever=_StubRetriever(_make_retrieval_result()),
        population_group="成人",
        ct_session=ct_session,
        ct_trace=[ct_rec],
        quant_record=quant,
        max_ct_probes_per_turn=5,
    )
    out = followup_agent.run_sync(
        "请全面检查胸内多个区域",
        deps=deps,
        usage_limits=UsageLimits(request_limit=10),
    )
    assert "已完成5次上限内复核" in out.output
    assert deps.turn_ct_probe_count == 5
    assert len(ct_session.asked_questions) == 5
