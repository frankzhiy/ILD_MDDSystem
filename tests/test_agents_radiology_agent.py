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
from agents.radiology_agent.reading_sheet import finalize_reading_record
from configs.llm_config import LLMParams
from schemas.case_views import BaseAnchors, RadiologyView
from schemas.mdd_state import TargetedQuery
from schemas.radiology_reading import HRCTReadingAssessment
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
        "objective_findings": [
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


def _reading_payload(*, fact_ids: list[str] | None = None) -> dict[str, Any]:
    refs = ["CT1"] if fact_ids is None else fact_ids
    return {
        "inspiratory_quality": "good",
        "inspiratory_quality_note": "",
        "distribution": {
            "craniocaudal": "lower_predominant",
            "craniocaudal_other": None,
            "symmetry": "symmetric",
            "axial": "subpleural_predominant",
            "axial_other": None,
            "subpleural_sparing": "no",
            "supporting_fact_ids": refs,
        },
        "fibrosis": {
            "reticulation": {
                "status": "present",
                "reticulation_type": "coarse",
                "distribution": ["subpleural"],
                "supporting_fact_ids": refs,
            },
            "traction_bronchiectasis": {
                "status": "present",
                "severity": "moderate",
                "distribution": ["peripheral"],
                "supporting_fact_ids": refs,
            },
            "honeycombing": {
                "status": "absent",
                "morphology": None,
                "wall": None,
                "distribution": [],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "architectural_distortion": {
                "status": "not_reported",
                "manifestations": [],
                "severity": None,
                "supporting_fact_ids": [],
            },
            "lobar_volume_loss": {
                "status": "absent",
                "laterality": None,
                "supporting_fact_ids": refs,
            },
        },
        "infiltrative_active": {
            "ggo": {
                "status": "absent",
                "density": None,
                "margin": None,
                "distribution": [],
                "with_fine_reticulation": None,
                "supporting_fact_ids": refs,
            },
            "consolidation": {
                "status": "absent",
                "morphology": [],
                "distribution": [],
                "air_bronchogram": None,
                "supporting_fact_ids": refs,
            },
            "nodules": {
                "status": "absent",
                "distribution": [],
                "morphology": [],
                "supporting_fact_ids": refs,
            },
        },
        "small_airway": {
            "mosaic_attenuation": {
                "status": "not_reported",
                "mosaic_type": None,
                "distribution": [],
                "supporting_fact_ids": [],
            },
            "air_trapping": {
                "status": "unassessable",
                "expiratory_confirmed": None,
                "severity": None,
                "unassessable_reason": "现有观察无法直接确认空气潴留。",
                "supporting_fact_ids": [],
            },
            "three_density_sign": {
                "status": "not_reported",
                "supporting_fact_ids": [],
            },
        },
        "cystic_emphysema": {
            "cysts": {
                "status": "absent",
                "shape": None,
                "wall": None,
                "distribution": [],
                "size": None,
                "supporting_fact_ids": refs,
            },
            "emphysema_bullae": {
                "status": "absent",
                "emphysema_types": [],
                "distribution": [],
                "supporting_fact_ids": refs,
            },
        },
        "other_findings": {
            "lymphadenopathy": {
                "status": "not_reported",
                "locations": [],
                "supporting_fact_ids": [],
            },
            "pleural_effusion": {
                "status": "absent",
                "amount": None,
                "supporting_fact_ids": refs,
            },
            "pleural_thickening": {
                "status": "absent",
                "extent": None,
                "supporting_fact_ids": refs,
            },
            "pleural_calcification": {
                "status": "absent",
                "supporting_fact_ids": refs,
            },
            "pulmonary_artery": {
                "mpa_enlarged": "unassessable",
                "mpa_measured_note": None,
                "pa_ao_ratio_enlarged": "unassessable",
                "pa_ao_measured_note": None,
                "unassessable_reason": "待定量测量或纵隔窗核实大血管径线。",
                "supporting_fact_ids": [],
            },
            "esophagus": {
                "status": "not_reported",
                "note": None,
                "supporting_fact_ids": [],
            },
        },
        "pattern_synthesis": {
            "primary_pattern": "可能UIP型",
            "primary_mixed_components": [],
            "primary_differentials": ["特发性肺纤维化", "CTD-ILD"],
            "secondary_pattern": None,
            "secondary_mixed_components": [],
            "secondary_differentials": [],
            "summary_rationale": "双下肺胸膜下网格伴牵拉性支扩，未见明确蜂窝。",
            "supporting_fact_ids": refs,
        },
    }


def _is_backfill_schema(info: AgentInfo) -> bool:
    final_tool = next(t for t in info.output_tools if t.name == "final_result")
    return "pattern_synthesis" in str(final_tool.parameters_json_schema)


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


@pytest.mark.parametrize("mode", ["initial", "recheck"])
def test_radiologist_keeps_ordered_clinical_reading_framework(mode):
    prompt = build_system_prompt(has_ct=True, mode=mode)
    dimensions = [
        "技术评估", "空间分布", "纤维化征象", "肺实质改变", "小气道病变", "囊性病变",
        "伴随征象", "模式识别与鉴别",
    ]
    positions = [prompt.index(f"{i}. {name}") for i, name in enumerate(dimensions, 1)]
    assert positions == sorted(positions)


def test_tool_schema_allows_all_eleven_domains_and_optional_initial_ct_probes() -> None:
    seen_tools: dict[str, dict[str, Any]] = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload())]
            )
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
    assert result.reading_record is not None
    assert result.reading_record.pattern_synthesis.primary_pattern == "可能UIP型"
    assert "inspect_ct" in seen_tools
    assert "query_id" not in seen_tools["inspect_ct"]["properties"]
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
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload())]
            )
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
    assert [obs.obs_id for obs in run_result.ct_trace] == ["CT1", "CT2", "CT3", "CT4", "CT5", "CT6"]
    assert len(ct_session.asked_questions) == 5
    assert len(ct_session.observations) == 6
    assert len(run_result.retrieval_trace) == 1
    assert retriever.calls[0][1] is not None
    assert retriever.calls[0][1].population_group == "pediatric"
    assert infer_population_group("12岁") == "pediatric"

    # Blind-read check: patient_name, local path, and ML resampling geometry must never leak into brain prompt
    prompt_text = captured_prompts[0]
    assert "HIDDEN_PATIENT_NAME" not in prompt_text
    assert "/secret/path/patient_dir" not in prompt_text
    assert "重采样" not in prompt_text
    assert "192×192×192" not in prompt_text
    for obs_id in ("[CT1]", "[CT2]", "[CT3]", "[CT4]", "[CT5]", "[CT6]"):
        assert obs_id in prompt_text


def test_probe_question_supports_single_and_contrastive_neutral_wording() -> None:
    from agents.radiology_agent.agent import probe_question

    single = probe_question("lower lobes", "honeycombing")
    assert "honeycombing" in single and "lower lobes" in single
    assert "clearly present" in single and "clearly absent" in single and "uncertain" in single

    contrast = probe_question("lower lobes", "honeycombing", contrast_finding="traction bronchiectasis")
    assert "Compare honeycombing versus traction bronchiectasis" in contrast
    assert "either, both, or neither" in contrast

    detail = probe_question("lung bases", "cysts", "emphysema", "wall thickness and shape")
    assert "cysts and emphysema in lung bases on this chest CT" in detail
    assert "wall thickness and shape" in detail and "cannot be assessed" in detail
    assert probe_question("hila", "nodules", "nodules", "size, count and morphology").count("nodules") == 1


def test_pass1_probes_split_fibrosis_triad_into_five_questions() -> None:
    from agents.radiology_agent.agent import _load_pass1_probe_prompts

    prompts = _load_pass1_probe_prompts()
    assert len(prompts) == 5
    assert "honeycombing" in prompts[2].lower()
    assert "traction bronchiectasis" in prompts[2].lower()
    assert "subpleural sparing" in prompts[1].lower()


def test_validator_rejects_fabricated_ct_id_and_chunk_id() -> None:

    attempts = 0
    backfill_attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts, backfill_attempts
        if _is_backfill_schema(info):
            backfill_attempts += 1
            if backfill_attempts == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args=_reading_payload(fact_ids=["CT88"]),
                        )
                    ]
                )
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload())]
            )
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
    assert backfill_attempts == 2
    assert result.opinion.objective_findings[0].supporting_fact_ids == ["CT1"]
    assert result.reading_record is not None


def test_missing_hrct_has_no_image_facts_or_model_calls() -> None:
    result = run_radiology_review(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="67岁", sex="男"), hrct_dicom_path=None),
        model=FunctionModel(lambda *_: pytest.fail("无图时没有可供影像科阅片的资料")),
        config=LLMParams(max_steps=4),
    )
    assert result.opinion.evidence_gaps[0].item == "本次胸部 CT"
    assert result.ct_trace == []
    assert result.series is None
    assert not result.opinion.objective_findings
    assert result.reading_record is None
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
    prior_reading = finalize_reading_record(
        HRCTReadingAssessment.model_validate(_reading_payload(fact_ids=["CT1"])),
        case_id="case_03",
        view=RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path="/fake"),
        series=ct_session.series_info,
        quant_record=None,
    )
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="verify_conflict",
            question="请核查上叶是否存在马赛克衰减或小叶中心结节。",
            objective_context="呼吸科提示存在吸气相与呼气相通气不均疑点。",
            source_specialties=["pulmonology"],
        )
    ]

    attempts = 0
    probe_limit_seen = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts, probe_limit_seen
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload(fact_ids=["CT1", "CT2"]))]
            )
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
                        args={"region": "upper lobes", "finding": "centrilobular nodules"},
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
        prior_reading=prior_reading,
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
    assert recheck_res.reading_record is not None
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


def test_radiology_pass2_routes_consult_vs_verify_conflict_and_allows_limited() -> None:
    view = RadiologyView(
        base_anchors=BaseAnchors(age="67岁", sex="男"),
        hrct_dicom_path="/fake",
    )
    ct_session = _StubCTSession(probe_texts=["Centrilobular nodules absent in upper lobes."])
    prior_ct = [ct_session.read_overview()]
    prior_opinion = SpecialistOpinion.model_validate(
        _opinion_payload(case_id="case_03", fact_ids=["CT1"], include_citation=False)
    )
    prior_reading = finalize_reading_record(
        HRCTReadingAssessment.model_validate(_reading_payload(fact_ids=["CT1"])),
        case_id="case_03",
        view=view,
        series=ct_session.series_info,
        quant_record=None,
    )
    retriever = _StubRetriever(_make_retrieval_result("chk-rad-01"))

    # 1) verify_conflict 仅引用 CT1 给出 confirmed → 被拦截，必须调 inspect_ct 后引用 CT2 才放行
    attempts = 0
    q_conflict = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="verify_conflict",
            question="请核查上叶是否存在小叶中心结节。",
            source_specialties=["pulmonology"],
        )
    ]

    def respond_conflict(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload(fact_ids=["CT1", "CT2"]))]
            )
        schema = next(t for t in info.function_tools if t.name == "inspect_ct").parameters_json_schema
        assert "query_id" not in schema["required"]
        assert schema["properties"]["query_id"]["enum"] == ["Q1"]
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
                        args={"region": "upper lobes", "finding": "centrilobular nodules"},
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
        prior_reading=prior_reading,
        prior_ct_trace=prior_ct,
        queries=q_conflict,
        model=FunctionModel(respond_conflict),
        config=LLMParams(max_steps=6),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert attempts == 3
    assert [r.obs_id for r in res_ct.ct_trace] == ["CT2"]
    assert res_ct.ct_trace[0].query_id == "Q1"

    # 2) consult 常规咨询可凭内部结构化阅片记录中的 CT1 直接作答，或回 limited_by_exam，不强制调 inspect_ct
    consult_prompts: list[str] = []
    q_consult = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="consult",
            question="初评记录中是否存在胸膜增厚或胸腔积液？",
            source_specialties=["pulmonology"],
        ),
        TargetedQuery(
            query_id="Q2",
            target_specialty="radiology",
            intent="consult",
            question="请核对本次影像是否存在网格影。",
            source_specialties=["pulmonology"],
        ),
        TargetedQuery(
            query_id="Q3",
            target_specialty="radiology",
            intent="consult",
            question="请核查呼气相是否见气体陷闭。",
            source_specialties=["pulmonology"],
        ),
    ]

    def respond_no_probe(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=_reading_payload(fact_ids=["CT1"]))]
            )
        schema = next(t for t in info.function_tools if t.name == "inspect_ct").parameters_json_schema
        assert "query_id" in schema["required"]
        assert schema["properties"]["query_id"]["enum"] == ["Q1", "Q2", "Q3"]
        consult_prompts.append(_collect_user_prompt(messages))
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
                                "answer": "初评结构化阅片记录已明确记为无胸膜增厚及胸腔积液（CT1）。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            },
                            {
                                "query_id": "Q2",
                                "target_specialty": "radiology",
                                "status": "confirmed",
                                "answer": "本次影像可见网格影。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            },
                            {
                                "query_id": "Q3",
                                "target_specialty": "radiology",
                                "status": "limited_by_exam",
                                "answer": "仅见吸气相序列，缺呼气相无法评估气体陷闭。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            },
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", fact_ids=["CT1"], include_citation=False
                        ),
                    },
                )
            ]
        )

    res_no_probe = run_radiology_recheck(
        "case_03",
        view,
        prior_opinion=prior_opinion,
        prior_reading=prior_reading,
        prior_ct_trace=prior_ct,
        queries=q_consult,
        model=FunctionModel(respond_no_probe),
        config=LLMParams(max_steps=4),
        retriever=retriever,
        ct_session=ct_session,
    )
    assert res_no_probe.ct_trace == []
    assert "prior_hrct_reading_record" in consult_prompts[0]
    assert '"intent": "consult"' in consult_prompts[0]
    assert res_no_probe.result.responses[0].status == "excluded"
    assert res_no_probe.result.responses[1].status == "confirmed"
    assert res_no_probe.result.responses[2].status == "limited_by_exam"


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
                    low_attenuation_pct=0.13,
                    high_attenuation_pct=10.99,
                    very_high_attenuation_pct=0.5,
                ),
                LungLobeMetrics(
                    lobe="lung_lower_lobe_right",
                    lobe_zh="右下叶",
                    volume_ml=503.0,
                    mean_hu=-636.6,
                    low_attenuation_pct=0.4,
                    high_attenuation_pct=41.11,
                    very_high_attenuation_pct=3.2,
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
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_reading_payload(fact_ids=["CT1", "Q1"]),
                    )
                ]
            )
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
    assert "Q1" in run_res.opinion.objective_findings[0].supporting_fact_ids
    assert run_res.reading_record is not None
    assert run_res.reading_record.other_findings.pulmonary_artery.mpa_enlarged == "unassessable"
    assert run_res.reading_record.other_findings.pulmonary_artery.pa_ao_ratio_enlarged == "unassessable"
    assert "31.8 mm" in (run_res.reading_record.other_findings.pulmonary_artery.mpa_measured_note or "")
    assert "Q1" in run_res.reading_record.other_findings.pulmonary_artery.supporting_fact_ids

    # Pass 2 针对纯定量问题的核查可直接凭 Q1 作答，无需强制重查 inspect_ct
    q_quant = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="verify_conflict",
            quantitative_only=True,
            question="请核实主肺动脉直径与 PA/Ao 比值。",
            source_specialties=["pulmonology"],
        )
    ]

    def respond_recheck(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_reading_payload(fact_ids=["CT1", "Q1"]),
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
        prior_reading=run_res.reading_record,
        prior_ct_trace=run_res.ct_trace,
        queries=q_quant,
        max_ct_probes=0,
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
    reading_rec = finalize_reading_record(
        HRCTReadingAssessment.model_validate(_reading_payload(fact_ids=["CT1", "Q1"])),
        case_id="case_03",
        view=RadiologyView(base_anchors=BaseAnchors(age="71岁", sex="男")),
        series=ct_session.series_info,
        quant_record=quant,
    )
    run_result = RadiologyRunResult(
        opinion=SpecialistOpinion.model_validate(
            _opinion_payload(case_id="case_03", fact_ids=["CT1", "Q1"], include_citation=False)
        ),
        reading_record=reading_rec,
        series=ct_session.series_info,
        ct_trace=[ct_rec],
        ct_quant=quant,
    )
    md = format_demo_markdown(
        run_result,
        qa_turns=[("主肺动脉宽不宽？", "PA/Ao为0.92，临界。")],
        qc_image_relpaths={"vessels": "qc_vessels.png", "esophagus": "qc_esophagus.png"},
    )
    assert "三维 CT 定量测量清单" in md
    assert "（Q1）" not in md
    assert "观察依据:" not in md
    assert "对应 CT 观察" not in md
    assert "[依据:" not in md
    assert "31.8 mm" in md
    assert "![大血管定量测量质控图](qc_vessels.png)" in md
    assert "![胸段食管定量测量质控图](qc_esophagus.png)" in md
    assert "附录：影像科完整 HRCT 结构化阅片表单" in md
    assert "<details>" in md

    out_dir = tmp_path / "demo_out"
    report_path = _save_demo_artifacts(
        out_dir,
        run_result,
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
                    args={"region": "upper lobes", "finding": "centrilobular nodules"},
                )
            ]
        )

    followup_agent = _build_followup_agent(FunctionModel(greedy_followup_text), retries=2)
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
    assert len(ct_session.asked_questions) == 1  # 五次重复请求只观察一次


@pytest.mark.parametrize("duplicate", [False, True])
def test_zero_probe_budget_cannot_confirm_morphology_or_duplicate_an_answer(duplicate: bool) -> None:
    session = _StubCTSession()
    initial = session.read_overview()
    payload = _opinion_payload(case_id="case_03", fact_ids=["CT1"], include_citation=False)
    attempts = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        if _is_backfill_schema(info):
            return ModelResponse(parts=[ToolCallPart("final_result", _reading_payload(fact_ids=["CT1"]))])
        assert "inspect_ct" not in {tool.name for tool in info.function_tools}
        attempts += 1
        response = dict(query_id="Q1", target_specialty="radiology",
                        status="confirmed" if attempts == 1 and not duplicate else "limited_by_exam",
                        answer="本轮未能重看图像", supporting_fact_ids=["CT1"])
        return ModelResponse(parts=[ToolCallPart("final_result", dict(
            responses=[response] * (2 if attempts == 1 and duplicate else 1), updated_opinion=payload,
        ))])

    result = run_radiology_recheck(
        "case_03", RadiologyView(base_anchors=BaseAnchors()),
        prior_opinion=SpecialistOpinion.model_validate(payload), prior_ct_trace=[initial],
        queries=[TargetedQuery(query_id="Q1", target_specialty="radiology",
                               intent="verify_conflict", question="请重核网格影")],
        max_ct_probes=0, ct_session=session, model=FunctionModel(respond),
        config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert attempts == 2
    assert result.result.responses[0].status == "limited_by_exam"


def test_recheck_backfill_receives_qa_without_keyword_collision() -> None:
    session = _StubCTSession()
    initial = session.read_overview()
    payload = _opinion_payload(case_id="case_03", fact_ids=["CT1"], include_citation=False)
    backfill_attempts = 0
    seen_backfill_prompt = ""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal backfill_attempts, seen_backfill_prompt
        if _is_backfill_schema(info):
            backfill_attempts += 1
            seen_backfill_prompt = "\n".join(
                str(part.content)
                for msg in messages
                for part in getattr(msg, "parts", [])
                if hasattr(part, "content")
            )
            reading = _reading_payload(fact_ids=["CT1"])
            reading["infiltrative_active"]["consolidation"]["status"] = "absent"
            reading["infiltrative_active"]["consolidation"]["unassessable_reason"] = None
            return ModelResponse(parts=[ToolCallPart("final_result", reading)])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "status": "limited_by_exam",
                                "answer": "因缺呼气相无法评估空气潴留，本次吸气相未见实变。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": payload,
                    },
                )
            ]
        )

    result = run_radiology_recheck(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors()),
        prior_opinion=SpecialistOpinion.model_validate(payload),
        prior_ct_trace=[initial],
        queries=[
            TargetedQuery(
                query_id="Q1",
                target_specialty="radiology",
                intent="verify_conflict",
                question="请复核双下叶是否存在实变及空气潴留。",
            )
        ],
        max_ct_probes=0,
        ct_session=session,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result()),
    )
    assert "recheck_qa:" in seen_backfill_prompt
    assert "limited_by_exam" in seen_backfill_prompt
    assert backfill_attempts == 1
    assert result.reading_record is not None
    assert result.reading_record.infiltrative_active.consolidation.status == "absent"


def test_radiology_recheck_unlimited_probes_and_deduplicates_same_question() -> None:
    session = _StubCTSession()
    initial = session.read_overview()
    prior_opinion = SpecialistOpinion.model_validate(
        _opinion_payload(case_id="case_03", chunk_id="chk-rad-01", fact_ids=["CT1"])
    )
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="verify_conflict",
            question="请复核多个肺野征象。",
        )
    ]

    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        del messages
        if _is_backfill_schema(info):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        _reading_payload(fact_ids=["CT1", "CT2", "CT3", "CT4", "CT5"]),
                    )
                ]
            )
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("inspect_ct", {"region": "upper lobes", "finding": "honeycombing"}),
                    ToolCallPart("inspect_ct", {"region": "lower lobes", "finding": "honeycombing"}),
                    ToolCallPart("inspect_ct", {"region": "subpleural lung", "finding": "subpleural sparing"}),
                    ToolCallPart("inspect_ct", {"region": "lung bases", "finding": "traction bronchiectasis"}),
                    # 同轮完全重复提问，应直接复用已有 obs_id 而不再调 ct_session.ask
                    ToolCallPart("inspect_ct", {"region": "upper lobes", "finding": "honeycombing"}),
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "status": "confirmed",
                                "answer": "已完成四处复核。",
                                "supporting_fact_ids": ["CT2", "CT3", "CT4", "CT5"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_03", chunk_id="chk-rad-01", fact_ids=["CT1", "CT2", "CT3", "CT4", "CT5"]
                        ),
                    },
                )
            ]
        )

    res = run_radiology_recheck(
        "case_03",
        RadiologyView(base_anchors=BaseAnchors(age="60岁")),
        prior_opinion=prior_opinion,
        prior_ct_trace=[initial],
        queries=queries,
        prior_retrieval_trace=[_make_retrieval_result("chk-rad-01")],
        ct_session=session,
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result("chk-rad-01")),
    )
    assert len(session.asked_questions) == 4
    assert len(res.ct_trace) == 4
    assert [rec.obs_id for rec in res.ct_trace] == ["CT2", "CT3", "CT4", "CT5"]


def test_recheck_run_backfill_false_keeps_prior_reading_and_dedups_rag() -> None:
    from agents.specialist_runtime import format_retrieval_for_agent

    initial = CTObservationRecord(
        obs_id="CT1",
        kind="overview",
        prompt="overview",
        text="Basal reticulation.",
        cached=False,
        elapsed_s=0.1,
    )
    prior_reading = finalize_reading_record(
        HRCTReadingAssessment.model_validate(_reading_payload(fact_ids=["CT1"])),
        case_id="case_04",
        view=RadiologyView(base_anchors=BaseAnchors(age="60岁")),
        series=None,
        quant_record=None,
    )
    prior_opinion = SpecialistOpinion.model_validate(
        _opinion_payload(case_id="case_04", chunk_id="chk-rad-01", fact_ids=["CT1"])
    )
    queries = [
        TargetedQuery(
            query_id="Q1",
            target_specialty="radiology",
            intent="consult",
            question="请说明胸膜下保留区情况。",
            objective_context="气促。",
            source_specialties=["pulmonology"],
        )
    ]
    seen_backfill = False

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal seen_backfill
        del messages
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        if "pattern_synthesis" in str(final_tool.parameters_json_schema):
            seen_backfill = True
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "responses": [
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "status": "not_recorded",
                                "answer": "初读未记录胸膜下保留区。",
                                "supporting_fact_ids": ["CT1"],
                                "cited_chunk_ids": [],
                            }
                        ],
                        "updated_opinion": _opinion_payload(
                            case_id="case_04", chunk_id="chk-rad-01", fact_ids=["CT1"]
                        ),
                    },
                )
            ]
        )

    res = run_radiology_recheck(
        "case_04",
        RadiologyView(base_anchors=BaseAnchors(age="60岁")),
        prior_opinion=prior_opinion,
        prior_reading=prior_reading,
        prior_ct_trace=[initial],
        queries=queries,
        prior_retrieval_trace=[_make_retrieval_result("chk-rad-01")],
        ct_session=_StubCTSession(),
        model=FunctionModel(respond),
        config=LLMParams(max_steps=4, max_retries=2),
        retriever=_StubRetriever(_make_retrieval_result("chk-rad-01")),
        run_backfill=False,
    )
    assert seen_backfill is False
    assert res.reading_record == prior_reading

    seen_ids: set[str] = set()
    first = format_retrieval_for_agent(_make_retrieval_result("chk-rad-01"), seen_ids)
    second = format_retrieval_for_agent(_make_retrieval_result("chk-rad-01"), seen_ids)
    assert "片段正文:" in first
    assert "片段正文:" not in second
    assert "chk-rad-01" in second
    assert "已返回完整原文" in second

def test_new_ct_probes_stop_on_first_native_failure():
    class UnavailableSession(_StubCTSession):
        attempts = 0

        def ask(self, question):
            self.attempts += 1
            raise ImportError("No Metal device available")

    session = UnavailableSession()
    initial = session.read_overview()

    def respond(messages, info):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "inspect_ct", {"region": region, "finding": "reticulation"}
                )
                for region in ("upper lobes", "lower lobes")
            ]
        )

    with pytest.raises(ImportError, match="No Metal device"):
        run_radiology_recheck(
            "case_03",
            RadiologyView(base_anchors=BaseAnchors(age="65岁", sex="男")),
            prior_opinion=SpecialistOpinion(
                case_id="case_03", specialty="radiology", clinical_summary="需复核。"
            ),
            prior_ct_trace=[initial],
            ct_session=session,
            queries=[
                TargetedQuery(
                    query_id="Q1", target_specialty="radiology", question="复核分布。"
                )
            ],
            model=FunctionModel(respond),
            config=LLMParams(max_steps=4),
            retriever=_StubRetriever(_make_retrieval_result()),
        )
    assert session.attempts == 1


@pytest.fixture
def study_with_alternatives(monkeypatch, request):
    from tools.ct_input import DicomSeriesInfo, SeriesParameters
    from tools.ct_reader.dicom import CTSeriesStack

    def stack(number, acquisition):
        meta = SeriesParameters(
            uid=f"1.2.789.{number}", number=str(number), manufacturer="GE", model="device", plane="轴位",
            frames=120, thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0,
            spacing_mm=1.0, spacing_source="位置", kernel="LUNG", kernel_type="肺核",
            window_center=-600, window_width=1500, acquisition=acquisition,
        )
        return CTSeriesStack(info=DicomSeriesInfo(**_StubCTSession().series_info.model_dump(), parameters=meta))

    stacks = [stack(1, "吸气"), stack(2, "吸气"), stack(3, "呼气 俯卧")]
    opened = []

    class Reader(_StubCTSession):
        def __init__(self, *, series_stack, **kwargs):
            opened.append(series_stack.info.parameters.reference)
            super().__init__(probe_texts=[getattr(request, "param", "No")])

        def close(self):
            pass

    monkeypatch.setattr("tools.ct_input.CTReadSession", Reader)
    return stacks, opened


@pytest.mark.parametrize(
    "budget,study_with_alternatives,expected",
    [(0, "No", "annotated_present"), (1, "No", "limited"), (1, "No spatial overlap.", "reviewed")],
    indirect=["study_with_alternatives"],
)
def test_primary_selection_and_optional_probe_on_another_series(study_with_alternatives, budget, expected, tmp_path):
    from llm.checkpoint import checkpoint_calls
    from agents.radiology_agent.reading_sheet import build_scan_info
    from tools.ct_input import CTStudySession

    stacks, opened = study_with_alternatives
    recommended, chosen, extra = [s.info.parameters.reference for s in stacks]
    view = RadiologyView(base_anchors=BaseAnchors(age="52岁", sex="女"), hrct_dicom_path="/fake")

    def respond(messages, info):
        prompt = _collect_user_prompt(messages)
        assert all(k in prompt for k in (recommended, chosen, extra))
        assert all(k not in prompt for k in ["1.2.789", "/secret/", "HIDDEN_PATIENT_NAME"])
        if _is_backfill_schema(info):
            assert "CT6" in prompt and "Q:" in prompt and "A: No" in prompt
            return ModelResponse(parts=[ToolCallPart("final_result", _reading_payload())])
        tools = [p.tool_name for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if not tools:
            return ModelResponse(parts=[ToolCallPart("read_primary", {"series_ref": chosen})])
        if "inspect_ct" not in tools:
            return ModelResponse(parts=[ToolCallPart("inspect_ct", {
                "series_ref": extra, "region": "both lungs", "finding": "cysts",
                "contrast_finding": "consolidation", "detail": "spatial overlap and separation",
            })])
        return ModelResponse(parts=[ToolCallPart("final_result", _opinion_payload(include_citation=False))])

    def run():
        with checkpoint_calls(tmp_path), CTStudySession(stacks, config=None, use_cache=False) as session:
            return run_radiology_review(
                "03", view, model=FunctionModel(respond), config=LLMParams(max_steps=5),
                retriever=_StubRetriever(_make_retrieval_result()), ct_session=session, max_ct_probes=budget,
            )

    result = run()
    restored = run()
    assert restored.ct_trace == result.ct_trace and restored.series == result.series
    assert opened == [chosen] + ([extra] if budget else [])
    assert result.series.parameters.reference == chosen
    assert result.model_dump()["series"]["parameters"]["reference"] == chosen
    assert [r.series_ref for r in result.ct_trace] == [chosen] * 6 + [extra] * budget
    scan = result.reading_record.scan_info
    assert scan.expiratory_phase == scan.prone_scan == expected
    if budget:
        last = result.ct_trace[-1]
        assert all(word in last.prompt for word in ("cysts", "consolidation", "spatial overlap"))
        limited = build_scan_info("03", view, result.series, [last.model_copy(update={"usable": False})])
        assert limited.expiratory_phase == limited.prone_scan == "limited"


@pytest.mark.parametrize("acquisition", ["呼气、俯卧", "时相未标注", "疑似呼气（物理判定）"])
def test_requested_view_uses_the_candidate_and_verifies_evidence(study_with_alternatives, acquisition):
    from schemas.ct_observation import VisualObservation
    from tools.ct_input import CTStudySession

    stacks, opened = study_with_alternatives
    stacks[-1].info.parameters.acquisition = acquisition
    primary = stacks[0].info.parameters.reference
    candidate = stacks[-1].info.parameters.reference
    prior = VisualObservation(obs_id="CT1", kind="overview", prompt="overview", text="No.",
                              series_ref=primary)
    attempts = 0

    def respond(messages, info):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return ModelResponse(parts=[ToolCallPart("inspect_ct", {
                "region": "both lungs", "finding": "reticulation",
            })])
        # 明确标注时模拟错引主序列。未标注时模拟把候选当成已确认的呼气相。
        known = acquisition == "呼气、俯卧"
        if attempts == 3 and not known:
            answer = dict(status="limited_by_exam", answer="本次未明确标注呼气相，无法确认。")
        else:
            ref = "CT1" if attempts == 2 and known else "CT2"
            answer = dict(status="excluded", answer="复核未见该征象。", supporting_fact_ids=[ref])
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "responses": [dict(query_id="EXP", target_specialty="radiology", **answer)],
            "updated_opinion": {"objective_findings": [
                dict(dimension="双肺", finding="未见网状影", supporting_fact_ids=["CT2"])
            ] if known and attempts == 4 else []},
        })])

    with CTStudySession(stacks, config=None, use_cache=False) as session:
        session.select_primary(primary)
        result = run_radiology_recheck(
            "03", RadiologyView(base_anchors=BaseAnchors()),
            prior_opinion=SpecialistOpinion.model_validate(
                _opinion_payload(case_id="03", fact_ids=["CT1"], include_citation=False)),
            prior_ct_trace=[prior],
            queries=[TargetedQuery(query_id="EXP", target_specialty="radiology",
                                   question="请复核呼气相。", required_ct_view="呼气相")],
            ct_session=session, model=FunctionModel(respond), max_ct_probes=1, run_backfill=False,
            config=LLMParams(max_steps=4, max_retries=2),
            retriever=_StubRetriever(_make_retrieval_result()),
        )
    # 错序列、只有答复缺少新增所见均退回。补正所见无需再次调用阅片器。
    assert attempts == (4 if acquisition == "呼气、俯卧" else 3) and opened == [candidate]
    assert result.ct_trace[0].series_ref == candidate
    answer = result.result.responses[0]
    if acquisition == "呼气、俯卧":
        assert answer.status == "excluded" and answer.supporting_fact_ids == ["CT2"]
        from mdd_orchestrator.mechanism_b import build_evidence_map
        from schemas.mdd_state import SharedMDDState
        shared = SharedMDDState(case_id="03", latest_opinions={"radiology": result.result.updated_opinion})
        evidence = build_evidence_map(shared)
        assert any(
            item.kind == "finding" and item.role == "radiology"
            and "未见网状影" in item.text and item.facts == ["CT2"]
            for item in (evidence.statements[k] for k in evidence.by_fact["CT2"])
        )
    else:
        assert answer.status == "limited_by_exam" and "未提供" not in answer.answer


@pytest.mark.parametrize("text,expected", [
    (" \t ", False),
    ("I can’t answer this request.", False),
    ("This image does not appear to be a valid CT. Please retry.", False),
    ("The input is not a valid\nchest CT image.", False),
    ("This image is not a valid CT angiogram. Bilateral reticulation is present.", True),
    ("No evidence of honeycombing. Expiratory views not available.", True),
])
def test_ct_availability_matches_cached_and_repeated_answers(text, expected):
    from agents.radiology_agent.observations import observe
    from tools.ct_metadata import format_observations, is_usable_observation

    session = _StubCTSession(probe_texts=[text])
    new = observe(session, [], "distribution")
    assert new.usable is expected
    legacy = new.model_copy(update={"usable": True, "cached": True})
    repeated = observe(session, [legacy], "distribution")
    assert repeated.obs_id == new.obs_id and repeated.usable is expected
    assert session.asked_questions == ["distribution"] and legacy.usable
    assert is_usable_observation(session.observations[0]) is expected
    assert not is_usable_observation(new.model_copy(update={"usable": False}))
    rendered = format_observations([legacy])
    assert (text in rendered) is expected and repeated.text == text


def test_refused_ct_id_cannot_support_either_opinion_or_hrct_sheet():
    invalid = "This image does not appear to be a valid CT."
    session = _StubCTSession(probe_texts=[invalid, "No honeycombing."])
    attempts = {False: 0, True: 0}

    def respond(messages, info):
        sheet = _is_backfill_schema(info)
        attempts[sheet] += 1
        if attempts[sheet] == 1:
            prompt = str(messages)
            assert invalid not in prompt and "无有效观察" in prompt
        refs = ["CT2" if attempts[sheet] == 1 else "CT1"]
        payload = _reading_payload(fact_ids=refs) if sheet else _opinion_payload(
            fact_ids=refs, include_citation=False,
        )
        return ModelResponse(parts=[ToolCallPart("final_result", payload)])

    result = run_radiology_review(
        "case_03", RadiologyView(base_anchors=BaseAnchors(age="67岁"), hrct_dicom_path="/fake"),
        model=FunctionModel(respond), config=LLMParams(max_steps=5),
        retriever=_StubRetriever(_make_retrieval_result()), ct_session=session,
    )
    assert attempts == {False: 2, True: 2}
    assert not result.ct_trace[1].usable and result.ct_trace[1].text == invalid
    assert result.opinion.objective_findings[0].supporting_fact_ids == ["CT1"]


@pytest.mark.parametrize("status", ["confirmed", "excluded", "limited_by_exam"])
def test_refused_probe_is_auditable_but_never_supports_a_recheck(status):
    session = _StubCTSession(probe_texts=["This image does not appear to be a valid CT."])
    prior = _opinion_payload(case_id="case_03", fact_ids=["CT1"], include_citation=False)
    attempts = 0

    def respond(messages, info):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return ModelResponse(parts=[ToolCallPart("inspect_ct", {
                "region": "upper lobes", "finding": "air trapping",
            })])
        assert "无有效观察" in str(messages)
        response = {
            "query_id": "check", "target_specialty": "radiology",
            "status": status if attempts == 2 else "limited_by_exam",
            "answer": "此次补阅未取得有效观察。",
            "supporting_fact_ids": ["CT2"] if attempts == 2 else [],
        }
        return ModelResponse(parts=[ToolCallPart("final_result", {
            "responses": [response], "updated_opinion": prior,
        })])

    result = run_radiology_recheck(
        "case_03", RadiologyView(base_anchors=BaseAnchors(age="60岁"), hrct_dicom_path="/fake"),
        prior_opinion=SpecialistOpinion.model_validate(prior), prior_ct_trace=[session.read_overview()],
        queries=[TargetedQuery(
            query_id="check", target_specialty="radiology", intent="verify_conflict", question="复核气体陷闭。",
        )],
        model=FunctionModel(respond), config=LLMParams(max_steps=5),
        retriever=_StubRetriever(_make_retrieval_result()), ct_session=session, run_backfill=False,
    )
    assert attempts == 3 and len(result.ct_trace) == 1
    assert not result.ct_trace[0].usable and result.ct_trace[0].query_id == "check"
    assert result.result.responses[0].status == "limited_by_exam"
    assert not result.result.responses[0].supporting_fact_ids


@pytest.mark.parametrize("answer", ["Yes", "No."])
def test_bare_yes_no_cannot_resolve_a_request_for_morphology(answer):
    from agents.radiology_agent.agent import probe_question
    from agents.radiology_agent.observations import observe

    session = _StubCTSession(probe_texts=[answer])
    question = probe_question("both lungs", "cysts", detail="wall thickness and shape")
    record = observe(session, [], question)
    assert not record.usable
    assert observe(session, [record], "Are cysts visible?").usable
