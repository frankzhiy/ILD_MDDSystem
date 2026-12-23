"""mdd_orchestrator/workflow.py：确定性状态机、多轮仲裁、熔断与异常透传测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from configs.llm_config import LLMParams
from intake.project import build_case_views
from intake.run import case_from_payload
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.workflow import run_mdd_workflow
from schemas.case_views import CaseViews
from schemas.mdd_state import AblationMode
from tests.factories import make_case_input, make_ild_record_json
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
    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error
        meta = DocumentMeta(
            document_id="doc-01",
            document_name="001_ATS_ERS_2022.pdf",
            doc_role="临床诊疗证据",
            clinical_stages=("诊断与鉴别",),
            disease_domains=("通用ILD",),
            special_scenarios=("常规",),
            population="成人",
            region_scope="国际",
            evidence_level="循证临床指南",
            publication_year=2022,
        )
        self._result = RetrievalResult(
            query="ILD MDD",
            chunks=[
                RetrievedChunk(
                    chunk_id="chk-wf-01",
                    document_id="doc-01",
                    document_name="001_ATS_ERS_2022.pdf",
                    content="ATS/ERS ILD diagnosis guideline excerpt.",
                    similarity=0.89,
                    meta=meta,
                )
            ],
            applied_stage="strict",
            matched_document_count=1,
        )

    def retrieve(self, query: str, filt: RetrievalFilter | None = None) -> RetrievalResult:
        del query, filt
        if self._error is not None:
            raise self._error
        return self._result


class _StubCTSession:
    def __init__(self) -> None:
        self._series = CTSeriesInfo(
            label="轴位 · 肺窗",
            thickness="1.0",
            patient_key=("03", ""),
            patient_name="ANON",
            study_uid="1.2.3",
            study_date="20250929",
            kernel="LUNG",
            frames=400,
            source_path="/fake/03",
        )
        self._observations: list[CTObservationRecord] = []
        self.asked: list[str] = []

    @property
    def series_info(self) -> CTSeriesInfo:
        return self._series

    @property
    def observations(self) -> list[CTObservationRecord]:
        return list(self._observations)

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord:
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="overview",
            prompt=prompt or "overview",
            text="Subpleural and basal reticulation with mild GGO.",
            cached=False,
        )
        self._observations.append(rec)
        return rec

    def ask(self, question: str) -> CTObservationRecord:
        self.asked.append(question)
        rec = CTObservationRecord(
            obs_id=f"CT{len(self._observations) + 1}",
            kind="probe",
            prompt=question,
            text="No centrilobular nodules; subpleural sparing absent.",
            cached=False,
        )
        self._observations.append(rec)
        return rec


def _make_views(*, has_hrct: bool = True) -> CaseViews:
    return build_case_views(
        make_case_input("03", hrct_dicom_path="/fake/03" if has_hrct else None)
    )


def _opinion_args(
    specialty: str,
    summary: str,
    *,
    fact_ids: list[str] | None = None,
) -> dict[str, Any]:
    chain = (
        [
            {
                "dimension": "核心依据",
                "finding": summary,
                "supporting_fact_ids": fact_ids,
                "cited_chunk_ids": [],
            }
        ]
        if fact_ids
        else []
    )
    return {
        "case_id": "03",
        "specialty": specialty,
        "clinical_summary": summary,
        "objective_findings": chain,
        "differential_diagnoses": [],
        "evidence_gaps": [],
        "cross_specialty_queries": [],
        "cited_guidelines": [],
    }


def _reading_args(
    *,
    fact_ids: list[str] | None = None,
    primary_pattern: str = "可能UIP型",
) -> dict[str, Any]:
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
                "reticulation_type": "fine",
                "distribution": ["subpleural"],
                "supporting_fact_ids": refs,
            },
            "traction_bronchiectasis": {
                "status": "absent",
                "severity": None,
                "distribution": [],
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
                "status": "present",
                "density": "faint",
                "margin": "ill_defined",
                "distribution": ["diffuse"],
                "with_fine_reticulation": "yes",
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
            "primary_pattern": primary_pattern,
            "primary_mixed_components": [],
            "primary_differentials": ["CTD-ILD"],
            "secondary_pattern": None,
            "secondary_mixed_components": [],
            "secondary_differentials": [],
            "summary_rationale": "双下肺胸膜下细网格伴磨玻璃影。",
            "supporting_fact_ids": refs,
        },
    }


def _role_configs() -> dict[str, LLMParams]:
    return {
        "radiology": LLMParams(max_steps=6),
        "pulmonology": LLMParams(max_steps=6),
        "rheumatology": LLMParams(max_steps=6),
        "pathology": LLMParams(max_steps=6),
        "chair": LLMParams(max_steps=6),
        "reporter": LLMParams(max_steps=4),
    }


def _reporter_model_for_workflow() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        return ModelResponse(parts=[ToolCallPart("final_result", {"assessment": "目前倾向纤维化性间质性肺疾病。"})])

    return FunctionModel(respond)


def _chair_model_for_workflow(
    *,
    dispatch_round1: list[dict[str, Any]],
    unresolved_on_stop: bool = False,
    conclusion_fact_ids: list[str] | None = None,
) -> FunctionModel:
    arb_calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal arb_calls
        tool_names = {t.name for t in info.function_tools}
        # baseline_gating 和 arbitration 挂载了 search_guidelines；evidence_merge 无工具
        if "search_guidelines" not in tool_names:
            merged_conflicts = (
                [
                    {
                        "conflict_id": "D1",
                        "is_core": True,
                        "topic": "影像气道受累征象",
                        "involved_specialties": ["radiology", "pulmonology"],
                        "summary": (
                            "影像与呼吸仍存在不同解读"
                            if unresolved_on_stop
                            else "影像 Pass 2 已排除小叶中心结节"
                        ),
                        "resolved": not unresolved_on_stop,
                        "resolution_note": (
                            "已达讨论轮次上限保留分歧"
                            if unresolved_on_stop
                            else "已由 CT2 核实排除"
                        ),
                    }
                ]
                if dispatch_round1
                else []
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "established_phenotype": None,
                            "working_pattern": None,
                            "working_diagnosis": None,
                            "resolved_false_gaps": [
                                {
                                    "original_specialty": "pulmonology",
                                    "item": "自身抗体谱",
                                    "resolved_by_specialty": "rheumatology",
                                    "evidence_summary": "抗 EJ 阳性、抗 SSA/Ro52kD 阳性",
                                }
                            ],
                            "pending_gaps": [],
                            "true_gaps": [],
                            "confirmed_key_findings": ["抗 EJ 阳性", "胸膜下网格"],
                            "updated_conflicts": merged_conflicts,
                        },
                    )
                ]
            )

        # 区分 arbitration 与 baseline_gating（通过 final_result schema 中是否有 final_stage）
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        is_gating = "final_stage" in str(final_tool.parameters_json_schema)
        if is_gating:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "final_stage": 2,
                            "stage_rationale": "肌炎抗体阳性伴肺弥散受限，尚待肌酶与肌活检/肌电图评估。",
                            "stage_cited_guidelines": [],
                            "conclusions": [
                                {
                                    "diagnosis": "抗合成酶综合征相关 ILD",
                                    "priority": "primary",
                                    "support_strength": "strong",
                                    "rationale": "抗 EJ 阳性与雷诺现象支持。",
                                    "supporting_fact_ids": (
                                        conclusion_fact_ids
                                        if conclusion_fact_ids is not None
                                        else ["R2"]
                                    ),
                                    "supporting_specialties": ["rheumatology", "radiology"],
                                    "limiting_points": [],
                                    "cited_guidelines": [],
                                }
                            ],
                            "recommended_workups": [
                                {
                                    "item": "肌酶谱检查",
                                    "priority": "targeted",
                                    "purpose": "评估肌炎活动度",
                                    "expected_impact": "进一步支持 CTD-ILD 分类",
                                    "feasibility_note": "评估耐受后进行",
                                    "cited_guidelines": [],
                                }
                            ],
                        },
                    )
                ]
            )

        arb_calls += 1
        if arb_calls == 1 and dispatch_round1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "consensus_points": ["存在纤维化性肺间质病变"],
                            "identified_conflicts": ["待明确是否伴气道受累征象"],
                            "auto_resolved_queries": ["风湿抗体已由风湿科明确"],
                            "dispatched_queries": dispatch_round1,
                            "conflicts": [
                                {
                                    "conflict_id": "D1",
                                    "is_core": True,
                                    "topic": "影像气道受累征象",
                                    "involved_specialties": ["radiology", "pulmonology"],
                                    "summary": "需影像复核是否见小叶中心结节",
                                    "resolved": False,
                                    "resolution_note": "",
                                }
                            ],
                            "chair_notes": "派发首轮定向核查。",
                        },
                    )
                ]
            )

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "consensus_points": ["多学科核查完成"],
                        "identified_conflicts": [],
                        "auto_resolved_queries": [],
                        "dispatched_queries": [],
                        "conflicts": (
                            [
                                {
                                    "conflict_id": "D1",
                                    "is_core": True,
                                    "topic": "影像气道受累征象",
                                    "involved_specialties": ["radiology", "pulmonology"],
                                    "summary": (
                                        "影像与呼吸仍存在不同解读"
                                        if unresolved_on_stop
                                        else "影像 Pass 2 已排除小叶中心结节"
                                    ),
                                    "resolved": not unresolved_on_stop,
                                    "resolution_note": (
                                        "已达讨论轮次上限保留分歧"
                                        if unresolved_on_stop
                                        else "已由 CT2 核实排除"
                                    ),
                                }
                            ]
                            if dispatch_round1
                            else []
                        ),
                        "chair_notes": "仲裁收敛。",
                    },
                )
            ]
        )

    return FunctionModel(respond)


def _specialist_model(specialty: str, *, has_hrct: bool = True) -> FunctionModel:
    default_facts = {
        "radiology": ["CT1"] if has_hrct else [],
        "pulmonology": ["S1"],
        "rheumatology": ["R2"],
    }.get(specialty, [])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        final_tool = next(t for t in info.output_tools if t.name == "final_result")
        schema_str = str(final_tool.parameters_json_schema)
        if "pattern_synthesis" in schema_str:
            is_after_recheck = any(
                "prior_hrct_reading_record:" in str(part.content)
                for msg in messages
                for part in getattr(msg, "parts", [])
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args=_reading_args(
                            fact_ids=["CT1", "CT7"] if is_after_recheck else ["CT1"],
                            primary_pattern="NSIP型" if is_after_recheck else "可能UIP型",
                        ),
                    )
                ]
            )
        is_recheck = "updated_opinion" in schema_str
        if is_recheck:
            if specialty == "radiology":
                has_probe = any(
                    isinstance(part, ToolReturnPart)
                    and "No centrilobular nodules" in str(part.content)
                    for msg in messages
                    for part in getattr(msg, "parts", [])
                )
                if not has_probe and any(t.name == "inspect_ct" for t in info.function_tools):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="inspect_ct",
                                args={"region": "both lungs", "finding": "centrilobular nodules"},
                            )
                        ]
                    )
            recheck_facts = ["CT7"] if specialty == "radiology" else default_facts
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={
                            "responses": [
                                {
                                    "query_id": "Q1",
                                    "target_specialty": specialty,
                                    "status": "excluded",
                                    "answer": "复核未见小叶中心结节。",
                                    "supporting_fact_ids": recheck_facts,
                                    "cited_chunk_ids": [],
                                }
                            ],
                            "updated_opinion": _opinion_args(
                                specialty,
                                f"{specialty} 复核更新结论",
                                fact_ids=recheck_facts,
                            ),
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args=_opinion_args(
                        specialty,
                        f"{specialty} 初评结论",
                        fact_ids=default_facts,
                    ),
                )
            ]
        )

    return FunctionModel(respond)


def test_workflow_happy_path_pass2_merge_gating_and_outputs(tmp_path: Path) -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=2,
        output_dir=tmp_path,
        save_outputs=True,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节或胸膜下保留区。",
                        "context_fact_ids": ["S1"],
                        "clinical_hypothesis": "请核查是否符合气道受累。",
                        "source_specialties": ["pulmonology"],
                    }
                ]
            ),
        },
    )

    assert out_dir is not None
    assert "reporter" in trace.llm_metadata
    assert any(c.label == "reporter" for c in trace.metrics.llm_calls)
    assert out_dir.name.endswith(trace.run_id)
    from mdd_orchestrator.reporter import read_published_trace
    assert read_published_trace(out_dir, views.case_id, "A").run_id == trace.run_id
    assert json.loads((out_dir / f"{out_dir.name}_decision.json").read_text())["metrics"] == trace.metrics.model_dump()
    assert trace.case_views.radiology_view.hrct_dicom_path is None
    for path in out_dir.iterdir():
        raw = path.read_text()
        assert "/fake/03" not in raw and "ANON" not in raw and '"1.2.3"' not in raw
    query = trace.arbitration_rounds[0].dispatched_queries[0]
    assert query.context_fact_ids == ["S1"]
    assert query.objective_context == next(
        f.content for f in views.pulmonology_view.clinical_facts if f.fact_id == "S1"
    )
    assert "[S1]" not in query.objective_context
    assert query.clinical_hypothesis
    assert ct_session.asked[-1].isascii()
    assert [rnd.conflicts[0].conflict_id for rnd in trace.arbitration_rounds] == ["D1", "D1"]
    assert not trace.arbitration_rounds[0].conflicts[0].resolved
    assert trace.metrics.conflicts_identified == trace.metrics.conflicts_resolved == 1
    assert (out_dir / f"{out_dir.name}_decision.json").is_file()
    assert (out_dir / f"{out_dir.name}.md").is_file()
    assert (out_dir / f"{out_dir.name}_trace.json").is_file()
    assert (out_dir / f"{out_dir.name}.html").is_file()
    md = (out_dir / f"{out_dir.name}.md").read_text()
    html = (out_dir / f"{out_dir.name}.html").read_text()
    assert "视觉原始输入" not in md and "视觉原始输入" in html
    assert '<body class="blind-mode">' in html and 'class="stage-banner audit-only' in html
    assert "radiology 复核更新结论" in md and "radiology 初评结论" not in md

    assert trace.metrics.active_specialties == ["radiology", "pulmonology", "rheumatology"]
    assert "pathology" not in trace.initial_opinions
    assert trace.metrics.arbitration_rounds_used == 2
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1}
    assert trace.metrics.ct_probes_pass1 == 5
    assert trace.metrics.ct_probes_pass2 == 1
    assert [r.obs_id for r in trace.raw_ct_observations] == [
        "CT1",
        "CT2",
        "CT3",
        "CT4",
        "CT5",
        "CT6",
        "CT7",
    ]
    assert trace.decision.final_stage == 2
    assert len(trace.decision.resolved_false_gaps) == 1
    assert trace.radiology_reading_initial is not None
    assert trace.radiology_reading_initial.pattern_synthesis.primary_pattern == "可能UIP型"
    assert trace.radiology_reading_latest is not None
    assert trace.radiology_reading_latest.pattern_synthesis.primary_pattern == "NSIP型"
    assert set(trace.latest_opinions["radiology"].model_dump().keys()) == {
        "case_id",
        "specialty",
        "clinical_summary",
        "objective_findings",
        "differential_diagnoses",
        "evidence_gaps",
        "cross_specialty_queries",
        "cited_guidelines",
    }


def test_workflow_max_rounds_fuse_preserves_unresolved_conflicts() -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, out_dir = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=True,
            ),
        },
    )

    assert out_dir is None
    assert trace.metrics.arbitration_rounds_used == 1
    assert len(trace.decision.unresolved_conflicts) == 1
    assert trace.decision.unresolved_conflicts[0].resolved is False


def test_workflow_last_round_recheck_updates_conflicts_via_evidence_merge() -> None:
    ct_session = _StubCTSession()
    views = _make_views(has_hrct=True)
    trace, _ = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=ct_session,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(
                dispatch_round1=[
                    {
                        "query_id": "Q1",
                        "target_specialty": "radiology",
                        "intent": "verify_conflict",
                        "question": "请核查是否存在小叶中心结节。",
                        "objective_context": "",
                        "source_specialties": ["pulmonology"],
                    }
                ],
                unresolved_on_stop=False,
                conclusion_fact_ids=["R2", "CT7"],
            ),
        },
    )

    assert trace.metrics.arbitration_rounds_used == 1
    assert trace.metrics.ct_probes_pass2 == 1
    assert trace.decision.resolved_conflicts
    assert trace.decision.resolved_conflicts[0].resolved is True
    assert trace.decision.unresolved_conflicts == []
    assert trace.metrics.conflicts_identified == 1
    assert trace.metrics.conflicts_resolved == 1
    assert trace.metrics.conflicts_unresolved == 0
    assert trace.decision.conclusions[0].supporting_fact_ids == ["R2", "CT7"]


@pytest.mark.parametrize("rounds", [0, 2])
def test_workflow_missing_hrct_never_triggers_pass2_and_does_not_hardcode_stage1(rounds: int) -> None:
    views = _make_views(has_hrct=False)
    trace, _ = run_mdd_workflow(
        case_views=views,
        ablation_mode="A",
        max_rounds=rounds,
        save_outputs=False,
        retriever=_StubRetriever(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", has_hrct=False),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.metrics.arbitration_rounds_used == min(rounds, 1)
    assert trace.metrics.has_hrct is False
    assert trace.raw_ct_observations == []
    assert trace.radiology_reading_initial is None
    assert trace.radiology_reading_latest is None
    assert trace.metrics.ct_probes_pass1 == 0
    assert trace.metrics.ct_probes_pass2 == 0
    assert trace.decision.final_stage == 2


def _ablation_models():
    def _ablation_chair_model() -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            schema_props = final_tool.parameters_json_schema.get("properties", {})
            # Mechanism B plan draft
            if "candidates" in schema_props:
                return ModelResponse(parts=[ToolCallPart("final_result", {"candidates": [{
                    "evidence_id": "S1", "claim": "病程依据"
                }]})])
            if "assessments" in schema_props:
                return ModelResponse(parts=[ToolCallPart("final_result", {"assessments": [{
                    "evidence_id": "S1", "action": "uncertain", "basis_ids": ["S1"], "finding": "病程待核对",
                    "affected_claim": "病程", "affects_primary": True,
                    "query": {"query_id": "Q", "target_specialty": "pulmonology",
                                        "question": "病程是否有明确记录？"}
                }]})])
            # Mechanism C partition draft
            if "items" in schema_props and "resolved_false_gaps" not in schema_props:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "review": {
                                    "diagnosis": "抗合成酶综合征相关ILD", "support_strength": "moderate",
                                    "supporting_ids": ["S1"], "discriminating_ids": ["S1"],
                                    "opposing_ids": [], "competing_ids": [], "rationale": "依据临床事实",
                                },
                                "items": [
                                    {
                                        "gap_id": "G1",
                                        "item": "抗Scl-70抗体",
                                        "bucket": "diagnostic",
                                        "source_items": ["m1"],
                                        "delay_consequence": "常规病因复核，可等候报告。", "urgent": False,
                                        "rationale": "核心鉴别",
                                        "finding": "抗Scl-70抗体", "result": "阳性", "feasibility": "可行",
                                    }
                                ]
                            },
                        )
                    ]
                )
            if "indications" in schema_props:
                return ModelResponse(parts=[ToolCallPart("final_result", {"indications": [{
                    "gap_id": "G1", "item": "抗Scl-70抗体", "finding": "抗Scl-70抗体", "reason": "病因鉴别",
                }]})])
            # Shared boundary probe
            if "imaging_pattern" in schema_props and "primary_etiology" in schema_props:
                data = json.loads(next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt"))
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "imaging_pattern": None,
                                "primary_etiology": "抗合成酶综合征相关ILD",
                                "anchor_stable": "S1" in data["observations"],
                                "rationale": "方向稳定",
                            },
                        )
                    ]
                )
            # Chair arbitration plan
            if "dispatched_queries" in schema_props:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "consensus_points": ["同意初评"],
                                "identified_conflicts": [],
                                "auto_resolved_queries": [],
                                "dispatched_queries": [],
                                "conflicts": [],
                                "chair_notes": "常规仲裁完成。",
                            },
                        )
                    ]
                )
            # Evidence merge
            if "resolved_false_gaps" in schema_props:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "established_phenotype": None,
                                "working_pattern": None,
                                "resolved_false_gaps": [],
                                "pending_gaps": [],
                                "true_gaps": [{"item":"抗Scl-70抗体", "reason_needed":"鉴别"}],
                                "confirmed_key_findings": ["临床线索完整"],
                                "working_diagnosis": {
                                    "diagnosis": "抗合成酶综合征相关ILD", "priority": "primary",
                                    "support_strength": "moderate", "rationale": "依据临床事实",
                                    "supporting_fact_ids": ["S1"], "supporting_specialties": ["pulmonology"]
                                },
                                "updated_conflicts": [],
                            },
                        )
                    ]
                )
            # Gating decision
            if "final_stage" in schema_props or "treatment_guidance" in schema_props:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "final_stage": 3,
                                "stage_rationale": "主诊断稳固且无核心分歧。",
                                "stage_cited_guidelines": [],
                                "conclusions": [
                                    {
                                        "diagnosis": "抗合成酶综合征相关ILD",
                                        "priority": "primary",
                                        "support_strength": "moderate",
                                        "rationale": "依据临床事实",
                                        "supporting_fact_ids": ["S1", "R2"],
                                        "supporting_specialties": ["pulmonology", "rheumatology"],
                                        "limiting_points": [],
                                        "cited_guidelines": [],
                                    }
                                ],
                                "recommended_workups": [],
                                "treatment_guidance": {
                                    "withholding_reason": "待补齐用药前安全基线后启动个体化方案。",
                                    "core_strategy": "控制炎症与监测呼吸状态。",
                                    "pre_treatment_safety": "完善肝肾功与感染排查。",
                                    "supportive_and_comorbidity_care": "监测氧合。",
                                    "monitoring_and_followup": "安全条件齐备后复评。",
                                    "cited_guidelines": [],
                                },
                            },
                        )
                    ]
                )
            raise AssertionError(f"Unexpected output schema keys: {sorted(schema_props)}")

        return FunctionModel(respond)

    def _pulm_with_candidate() -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if "responses" in info.output_tools[0].parameters_json_schema["properties"]:
                return ModelResponse(parts=[ToolCallPart("final_result", {
                    "responses": [{"query_id":"B-S1","target_specialty":"pulmonology","status":"confirmed",
                                   "answer":"病程有明确记录。","supporting_fact_ids":["S1"]}],
                    "updated_opinion": {"clinical_summary":"病程已经核实。"}
                })])
            args = _opinion_args("pulmonology", "pulmonology 初评结论", fact_ids=["S1"])
            args["differential_diagnoses"] = [
                {
                    "diagnosis": "抗合成酶综合征相关ILD",
                    "support_strength": "moderate",
                    "supporting_fact_ids": ["S1"],
                    "against_or_limiting_points": [],
                    "cross_specialty_dependencies": [],
                    "rationale": "核心呼吸临床线索支持",
                }
            ]
            return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=args)])

        return FunctionModel(respond)

    return {
        "radiology": _specialist_model("radiology", has_hrct=False),
        "pulmonology": _pulm_with_candidate(),
        "rheumatology": _specialist_model("rheumatology", has_hrct=False),
        "reporter": _reporter_model_for_workflow(),
        "chair": _ablation_chair_model(),
        "independent": _ablation_chair_model(),
    }


@pytest.mark.parametrize("mode", ["A", "A+B", "A+C", "A+B+C"])
def test_workflow_supports_all_four_ablation_modes_decoupled(mode: AblationMode, tmp_path: Path) -> None:
    def execute():
        with checkpoint_calls(tmp_path):
            return run_mdd_workflow(
                case_views=_make_views(has_hrct=False),
                ablation_mode=mode,
                max_rounds=1,
                save_outputs=False,
                retriever=_StubRetriever(),
                role_configs=_role_configs(),
                role_models=_ablation_models(),
            )[0]

    trace = execute()
    resumed = execute()
    assert resumed.metrics.llm_calls and all(call.restored for call in resumed.metrics.llm_calls)
    assert resumed.decision.model_dump(exclude={"metrics"}) == trace.decision.model_dump(exclude={"metrics"})
    assert resumed.falsification_result == trace.falsification_result
    assert resumed.gating_audit == trace.gating_audit
    assert ("independent" in trace.llm_metadata) == (mode != "A")
    assert trace.ablation_mode == mode
    assert trace.metrics.ablation_mode == mode
    expect_b = mode in ("A+B", "A+B+C")
    expect_c = mode in ("A+C", "A+B+C")
    assert (trace.falsification_result is not None) is expect_b
    assert (trace.gating_audit is not None) is expect_c
    if not expect_b and not expect_c:
        assert trace.metrics.boundary_probes_used == 0
    else:
        assert trace.metrics.boundary_probes_used >= 1
    assert trace.decision.final_stage == 3
    assert ("病程已经核实。" in trace.decision.narrative_report_md) is expect_b
    assert trace.metrics.falsification_rounds_used == int(expect_b)
    if expect_c:
        assert trace.gating_audit.probes_used == 2 - int(trace.gating_audit.reused_baseline)
        assert any(o.evidence_id == "S1" for o in trace.gating_audit.observations)
    if expect_b:
        assert trace.falsification_result.pivots[0].review == "confirmed"
        before = trace.falsification_result.pre_review_opinions
        assert before["pulmonology"].clinical_summary == "pulmonology 初评结论"
        assert trace.latest_opinions["pulmonology"].clinical_summary == "病程已经核实。"


def test_workflow_propagates_tool_errors_without_swallowing() -> None:
    with pytest.raises(RuntimeError, match="RAGFlow down"):
        run_mdd_workflow(
            case_views=_make_views(has_hrct=True),
            ct_session=_StubCTSession(),
            ablation_mode="A",
            save_outputs=False,
            retriever=_StubRetriever(error=RuntimeError("RAGFlow down")),
            role_configs=_role_configs(),
            role_models={
                "radiology": FunctionModel(
                    lambda m, i: ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="search_guidelines",
                                args={"query": "ILD", "disease_domains": ["通用ILD"]},
                            )
                        ]
                    )
                ),
                "pulmonology": _specialist_model("pulmonology"),
                "rheumatology": _specialist_model("rheumatology"),
                "chair": _chair_model_for_workflow(dispatch_round1=[]),
            },
        )


def test_workflow_propagates_ct_quant_to_trace() -> None:
    quant = CTQuantRecord(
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
                )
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
    trace, _ = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ablation_mode="A",
        max_rounds=1,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        ct_quant_record=quant,
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology", has_hrct=True),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.ct_quant is quant
    assert set(trace.tool_metadata.keys()) == {"ragflow", "ct_reader", "ct_quant"}
    assert "dataset_id" in trace.tool_metadata["ragflow"]
    for role, key in (("ct_reader", "weights_path"), ("ct_quant", "totalseg_python")):
        settings = trace.tool_metadata[role]
        assert key not in settings and "cache_dir" not in settings
        assert len(settings[f"{key}_id"]) == 64
        assert settings["cache_enabled"] is True
    assert trace.radiology_reading_latest is not None
    assert trace.radiology_reading_latest.other_findings.pulmonary_artery.mpa_enlarged == "unassessable"
    assert "31.8 mm" in (trace.radiology_reading_latest.other_findings.pulmonary_artery.mpa_measured_note or "")
    assert "Q1" in trace.radiology_reading_latest.other_findings.pulmonary_artery.supporting_fact_ids


@pytest.mark.parametrize("repeat", [True, False])
def test_workflow_deduplicates_rechecks_and_runs_final_backfill_once(repeat) -> None:
    backfill_calls = 0

    def _counting_radiology_model() -> FunctionModel:
        base = _specialist_model("radiology", has_hrct=True)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal backfill_calls
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            if "pattern_synthesis" in str(final_tool.parameters_json_schema):
                backfill_calls += 1
                is_after_recheck = any(
                    "prior_hrct_reading_record:" in str(part.content)
                    for msg in messages
                    for part in getattr(msg, "parts", [])
                )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args=_reading_args(
                                fact_ids=["CT1"],
                                primary_pattern="NSIP型" if is_after_recheck else "可能UIP型",
                            ),
                        )
                    ]
                )
            return base.function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    def _two_round_chair() -> FunctionModel:
        round_num = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal round_num
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            schema_str = str(final_tool.parameters_json_schema)
            if "dispatched_queries" in schema_str:
                round_num += 1
                qid = f"Q{round_num}"
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "consensus_points": ["一致"],
                                "identified_conflicts": [],
                                "auto_resolved_queries": [],
                                "dispatched_queries": [
                                    {
                                        "query_id": qid,
                                        "target_specialty": "radiology",
                                        "intent": "consult",
                                        "question": "请复核胸膜下分布。" if repeat or round_num == 1 else "请复核上叶分布。",
                                        "context_fact_ids": ["S1"],
                                        "source_specialties": ["pulmonology"],
                                    }
                                ],
                                "conflicts": [],
                                "chair_notes": f"第 {round_num} 轮",
                            },
                        )
                    ]
                )
            return _chair_model_for_workflow(dispatch_round1=[]).function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    def _multi_q_rad_model() -> FunctionModel:
        nonlocal backfill_calls
        base = _counting_radiology_model()

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            final_tool = next(t for t in info.output_tools if t.name == "final_result")
            schema_str = str(final_tool.parameters_json_schema)
            if "updated_opinion" in schema_str:
                prompt_text = " ".join(
                    str(part.content)
                    for msg in messages
                    for part in getattr(msg, "parts", [])
                )
                qid = "Q2" if '"query_id": "Q2"' in prompt_text else "Q1"
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="final_result",
                            args={
                                "responses": [
                                    {
                                        "query_id": qid,
                                        "target_specialty": "radiology",
                                        "status": "not_recorded",
                                        "answer": "未见额外记录。",
                                        "supporting_fact_ids": ["CT1"],
                                        "cited_chunk_ids": [],
                                    }
                                ],
                                "updated_opinion": _opinion_args(
                                    "radiology",
                                    f"radiology {qid} 更新",
                                    fact_ids=["CT1"],
                                ),
                            },
                        )
                    ]
                )
            return base.function(messages, info)  # type: ignore[misc]

        return FunctionModel(respond)

    trace, _ = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ablation_mode="A",
        max_rounds=2,
        save_outputs=False,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _multi_q_rad_model(),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _two_round_chair(),
        },
    )
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1 if repeat else 2}
    # 初评与仲裁结束后各回填一次，跳过中间轮次。
    assert backfill_calls == 2
    assert trace.radiology_reading_initial is not None
    assert trace.radiology_reading_latest is not None
    assert trace.radiology_reading_initial.pattern_synthesis.primary_pattern == "可能UIP型"
    assert trace.radiology_reading_latest.pattern_synthesis.primary_pattern == "NSIP型"
    assert len(trace.metrics.llm_calls) >= 7
    assert trace.metrics.total_llm_requests >= len(trace.metrics.llm_calls)


def test_workflow_case_input_preserves_registration_number_end_to_end(tmp_path: Path) -> None:
    case_input = case_from_payload(
        make_ild_record_json(
            record_id="03",
            patient_name="测试隐私姓名",
            registration_number="10128866",
        ),
        hrct_dicom_path="/fake/03",
    )
    trace, out_dir = run_mdd_workflow(
        case_input=case_input,
        ablation_mode="A",
        max_rounds=0,
        output_dir=tmp_path,
        save_outputs=True,
        retriever=_StubRetriever(),
        ct_session=_StubCTSession(),
        role_configs=_role_configs(),
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(dispatch_round1=[]),
        },
    )
    assert trace.case_id == "10128866"
    assert out_dir is not None
    assert out_dir.name == f"10128866_{trace.timestamp}_A_{trace.run_id}"
    html_file = out_dir / f"{out_dir.name}.html"
    assert html_file.is_file()
    html_text = html_file.read_text(encoding="utf-8")
    md_text = (out_dir / f"{out_dir.name}.md").read_text(encoding="utf-8")
    dec_text = (out_dir / f"{out_dir.name}_decision.json").read_text(encoding="utf-8")
    trace_text = (out_dir / f"{out_dir.name}_trace.json").read_text(encoding="utf-8")

    assert "<title>ILD-MDD 会诊产物报告 · 10128866</title>" in html_text
    assert "<strong>病例编号：</strong>10128866" in html_text
    assert "研究标识：" not in html_text
    assert "**病例编号**：10128866" in md_text
    assert '"case_id": "10128866"' in dec_text
    assert '"case_id": "10128866"' in trace_text
    for text in (html_text, md_text, dec_text, trace_text):
        assert "测试隐私姓名" not in text

def test_resume_completed_parallel_reviews_and_ct_followup(tmp_path):
    from pydantic_ai.exceptions import ModelAPIError

    def fail(messages, info):
        raise ModelAPIError("test", "test failure")

    def run(reporter):
        with checkpoint_calls(tmp_path):
            return run_mdd_workflow(
                case_views=_make_views(has_hrct=True),
                ct_session=_StubCTSession(),
                retriever=_StubRetriever(),
                role_configs=_role_configs(),
                save_outputs=False,
                role_models={
                    "radiology": _specialist_model("radiology"),
                    "pulmonology": _specialist_model("pulmonology"),
                    "rheumatology": _specialist_model("rheumatology"),
                    "chair": _chair_model_for_workflow(
                        dispatch_round1=[
                            {
                                "query_id": "Q1",
                                "target_specialty": "radiology",
                                "intent": "verify_conflict",
                                "question": "请核实小叶中心结节。",
                                "context_fact_ids": ["S1"],
                                "source_specialties": ["pulmonology"],
                            }
                        ]
                    ),
                    "reporter": reporter,
                },
            )[0]

    with pytest.raises(ModelAPIError, match="test failure"):
        run(FunctionModel(fail))
    for path in tmp_path.glob("*.json"):
        assert "/fake/03" not in path.read_text()
    trace = run(_reporter_model_for_workflow())
    assert [c.label for c in trace.metrics.llm_calls if not c.restored] == ["reporter"]
    assert trace.metrics.ct_probes_pass2 == 1
    assert [o.obs_id for o in trace.raw_ct_observations] == [
        f"CT{i}" for i in range(1, 8)
    ]
    assert (
        trace.latest_opinions["radiology"].clinical_summary == "radiology 复核更新结论"
    )


@pytest.mark.parametrize("mode", ["A", "A+B", "A+C", "A+B+C"])
def test_confirmed_phenotype_survives_unknown_etiology(mode, tmp_path):
    from schemas.mdd_decision import MDDTrace

    def respond(messages, info):
        schema = info.output_tools[0].parameters_json_schema
        props = schema["properties"]
        payload = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        if "dispatched_queries" in props:
            out = {"consensus_points": ["肺部病变性质已有依据。"]}
        elif "candidates" in props:
            out = {"candidates": []}
        elif "established_phenotype" in props:
            assert {
                "established_phenotype",
                "working_pattern",
            } <= set(schema["required"])
            assert "working_diagnosis" in props and "working_diagnosis" not in schema["required"]
            out = {
                "established_phenotype": {
                    "diagnosis": "纤维化性间质性肺疾病",
                    "support_strength": "strong",
                    "rationale": "网状影伴牵拉性支气管扩张。",
                    "supporting_fact_ids": ["CT1"],
                    "supporting_specialties": ["radiology"],
                },
                "working_pattern": "可能UIP型",
                "etiology_limitation": "尚未找到能区分主要病因的资料。",
                "true_gaps": [
                    {"item": name, "reason_needed": "影响鉴别。"}
                    for name in ("核实既往暴露", "当前不可行的检查")
                ],
            }
        elif "primary_etiology" in props:
            out = {"primary_etiology": ""}
        elif "items" in props:
            assert payload["working_diagnosis"] is None
            assert payload["established_phenotype"] == "纤维化性间质性肺疾病"
            out = {
                "review": None,
                "items": [
                    dict(
                        item=name,
                        source_items=[key for key, gap in payload["raw_gaps"].items() if gap["item"] == name],
                        bucket=bucket,
                        gap_id="temp",
                        rationale="鉴别病因。",
                        delay_consequence="可在复评时核实。", urgent=False,
                        feasibility="核对原始资料。",
                        finding="暴露",
                        result="存在",
                    )
                    for name, bucket in [
                        ("核实既往暴露", "diagnostic"),
                        ("当前不可行的检查", "infeasible"),
                    ]
                ]
            }
        elif "basic_gap_ids" in props:
            assert list(payload["gating_constraints"]["basic_options"]) == ["G1"]
            out = {"basic_gap_ids": ["G1"]}
        elif "final_stage" in props:
            out = {
                "final_stage": 1,
                "stage_rationale": "病因未定。",
                "recommended_workups": [
                    dict(
                        item="核实既往暴露",
                        priority="essential",
                        purpose="鉴别病因。",
                        expected_impact="明确病因。",
                        feasibility_note="核对原始资料。",
                    )
                ],
            }
        elif "assessment" in props:
            assert "各科意见" not in payload and "初评结论" not in str(payload)
            assert payload["影像模式"] == "可能UIP型" and payload["会诊结论"] == []
            assert "纤维化性间质性肺疾病" in payload["已确认的肺部病变"]
            out = {"assessment": "纤维化性间质性肺疾病，呈可能UIP型，病因待查。"}
        else:
            pytest.fail(f"未预期的模型任务 {list(props)}")
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    trace, folder = run_mdd_workflow(
        case_views=_make_views(has_hrct=True),
        ct_session=_StubCTSession(),
        ablation_mode=mode,
        retriever=_StubRetriever(),
        role_configs=_role_configs(),
        output_dir=tmp_path,
        save_outputs=True,
        role_models={
            "radiology": _specialist_model("radiology"),
            "pulmonology": _specialist_model("pulmonology"),
            "rheumatology": _specialist_model("rheumatology"),
            "chair": FunctionModel(respond),
            "independent": FunctionModel(respond),
            "reporter": FunctionModel(respond),
        },
    )
    saved = MDDTrace.model_validate_json(next(folder.glob("*_trace.json")).read_bytes())
    decision = saved.decision
    assert decision.final_stage == 1 and decision.treatment_guidance is None
    assert decision.working_pattern == "可能UIP型"
    assert decision.conclusions == [trace.merged_evidence.established_phenotype]
    assert decision.conclusions[0].priority == "phenotype"
    assert decision.conclusions[0].supporting_fact_ids == ["CT1"]
    assert [w.item for w in decision.recommended_workups] == ["核实既往暴露"]
    md = next(folder.glob("*.md")).read_text()
    assert md.count("纤维化性间质性肺疾病，呈可能UIP型，病因待查。") == 1
    assert "当前不可行的检查" not in md and "Stage" not in md
    for op in trace.latest_opinions.values():
        assert md.count(op.clinical_summary) == 1
    assert "已确认的肺部病变" in (folder / f"{folder.name}.html").read_text()


def test_corrected_evidence_is_reassessed_before_c_and_never_restored_in_terminal_decision():
    models = _ablation_models()
    chair = models["chair"].function
    independent = models["independent"].function
    seen = []

    def audit(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        payload = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        if "assessments" in props:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "assessments": [
                                {
                                    "evidence_id": "S1",
                                    "action": "withdraw",
                                    "basis_ids": ["R2"],
                                    "finding": "另一份原始记录明确推翻该观察。",
                                    "affects_primary": True,
                                    "affected_claim": "原有主判断失去主要支持。",
                                }
                            ]
                        },
                    )
                ]
            )
        if "primary_etiology" in props:
            assert "抗合成酶综合征" not in str(payload)
            seen.append(set(payload["observations"]))
            if "S1" not in payload["observations"]:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "final_result",
                            {
                                "primary_etiology": "另一工作诊断",
                                "support_ids": ["R2"],
                                "anchor_stable": True,
                            },
                        )
                    ]
                )
        if "candidate_1" in props:
            return ModelResponse(
                parts=[ToolCallPart("final_result", dict.fromkeys(props, False))]
            )
        return independent(messages, info)

    def review(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        payload = json.loads(
            next(
                p.content
                for m in messages
                for p in m.parts
                if p.part_kind == "user-prompt"
            )
        )
        if "resolved_false_gaps" in props:
            assert "抗合成酶综合征" not in str(payload)
            assert [e["supporting_fact_ids"] for e in payload["observations"]] == [["R2"]]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "established_phenotype": None,
                            "working_diagnosis": None,
                            "working_pattern": None,
                            "etiology_limitation": "原有依据已经撤销。",
                        },
                    )
                ]
            )
        if "items" in props:
            assert payload["eligible_hypotheses"] == ["另一工作诊断"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "items": [],
                            "review": {
                                "diagnosis": "另一工作诊断",
                                "support_strength": "moderate",
                                "supporting_ids": ["R2"],
                                "discriminating_ids": ["R2"],
                                "opposing_ids": [],
                                "competing_ids": [],
                                "rationale": "已有独立的临床依据。",
                            },
                        },
                    )
                ]
            )
        if "treatment_guidance" in props:
            assert (
                payload["merged_evidence"]["working_diagnosis"]["diagnosis"]
                == "另一工作诊断"
            )
            assert "抗合成酶综合征" not in str(payload)
        return chair(messages, info)

    models.update(chair=FunctionModel(review), independent=FunctionModel(audit))
    trace, _ = run_mdd_workflow(
        case_views=_make_views(has_hrct=False),
        ablation_mode="A+B+C",
        role_models=models,
        role_configs=_role_configs(),
        retriever=_StubRetriever(),
        max_rounds=0,
        save_outputs=False,
    )
    assert trace.gating_audit and not trace.gating_audit.reused_baseline
    assert trace.falsification_result.withdrawn_ids == {"S1"}
    assert trace.merged_evidence.working_diagnosis is None
    assert seen.count({"R2"}) == 2 and seen.count({"R2", "S1"}) == 1
    assert trace.decision.final_stage == 3
    assert trace.decision.conclusions[0].supporting_fact_ids == ["R2"]
    assert not trace.conflicts


def test_last_round_returns_only_verified_targets_to_dependent_specialist():
    def radiology(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" in props:
            assert "Q1.2" in str(messages)
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "responses": [
                    dict(query_id="Q1", target_specialty="radiology", status="excluded",
                         answer="未见该征象。", supporting_fact_ids=["CT1"]),
                    dict(query_id="Q1.2", target_specialty="radiology", status="limited_by_exam",
                         answer="呼气相无法核实。"),
                ],
            })])
        if "pattern_synthesis" in props:
            return ModelResponse(parts=[ToolCallPart("final_result", _reading_args(fact_ids=["CT1"]))])
        return _specialist_model("radiology").function(messages, info)

    def clinical(messages, info):
        if "updated_opinion" in info.output_tools[0].parameters_json_schema["properties"]:
            text = str(messages)
            assert "未见该征象" in text and "CT1" in text and "呼气相无法核实" not in text
            return ModelResponse(parts=[ToolCallPart("final_result", {
                "responses": [dict(query_id="Q1.rheumatology", target_specialty="rheumatology",
                                   status="confirmed", answer="撤回相关推断。", supporting_fact_ids=["R2"])],
                "updated_opinion": dict(clinical_summary="撤回依赖该征象的推断。", differential_diagnoses=[],
                                        cross_specialty_queries=[]),
            })])
        return _specialist_model("rheumatology").function(messages, info)

    trace, _ = run_mdd_workflow(
        case_views=_make_views(), ablation_mode="A", max_rounds=1, save_outputs=False,
        retriever=_StubRetriever(), ct_session=_StubCTSession(), role_configs=_role_configs(),
        role_models={
            "radiology": FunctionModel(radiology), "rheumatology": FunctionModel(clinical),
            "pulmonology": _specialist_model("pulmonology"), "reporter": _reporter_model_for_workflow(),
            "chair": _chair_model_for_workflow(dispatch_round1=[
                dict(query_id="Q1", target_specialty="radiology", question="原观察有无该征象？",
                     additional_questions=["呼气相是否支持？"], reassess_by=["rheumatology"])
            ]),
        },
    )
    assert trace.metrics.recheck_calls_by_specialty == {"radiology": 1, "rheumatology": 1}
    assert [r.status for r in trace.arbitration_rounds[0].responses] == [
        "excluded", "limited_by_exam", "confirmed",
    ]
    assert "撤回" in trace.latest_opinions["rheumatology"].clinical_summary
    assert "撤回" not in trace.initial_opinions["rheumatology"].clinical_summary


@pytest.mark.parametrize("include_available", [False, True])
def test_partial_ct_catalog_answers_only_missing_requests_directly(include_available, tmp_path):
    from tools.ct_input import DicomSeriesInfo, SeriesParameters

    session = _StubCTSession()
    session._series = DicomSeriesInfo(
        **session.series_info.model_dump(),
        parameters=SeriesParameters(
            uid="1.2.3.9", number="9", manufacturer="GE", model="CT", plane="轴位",
            frames=400, thickness_mm=1.0, pixel_spacing_mm=(0.7, 0.7), spacing_tag_mm=1.0,
            spacing_mm=1.0, spacing_source="位置", kernel="LUNG", kernel_type="肺核",
            window_center=-600, window_width=1500, acquisition="吸气、仰卧",
        ),
    )
    queries = [
        dict(query_id="EXP", target_specialty="radiology", question="调阅呼气相核实空气潴留。",
             required_ct_view="呼气相"),
        dict(query_id="PRONE", target_specialty="radiology", question="调阅俯卧位核实背侧影。",
             required_ct_view="俯卧位"),
    ]
    if include_available:
        queries.insert(1, dict(query_id="Q1", target_specialty="radiology", intent="verify_conflict",
                               question="核查吸气相小叶中心结节。", required_ct_view="吸气相"))

    calls = []
    def radiology(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"]
        if "updated_opinion" in props:
            assert include_available and "调阅呼气相核实" not in str(messages)
            calls.append("recheck")
        if "pattern_synthesis" in props:
            calls.append("sheet")
        return _specialist_model("radiology").function(messages, info)

    chair_model = _chair_model_for_workflow(dispatch_round1=queries)

    def chair(messages, info):
        assert "呼气相（本次未提供）" in str(messages)
        return chair_model.function(messages, info)

    trace, out_dir = run_mdd_workflow(
        case_views=_make_views(), ablation_mode="A", max_rounds=2, save_outputs=True, output_dir=tmp_path,
        retriever=_StubRetriever(), ct_session=session, role_configs=_role_configs(),
        role_models={
            "radiology": FunctionModel(radiology), "rheumatology": _specialist_model("rheumatology"),
            "pulmonology": _specialist_model("pulmonology"), "reporter": _reporter_model_for_workflow(),
            "chair": FunctionModel(chair),
        },
    )
    html = (out_dir / f"{out_dir.name}.html").read_text()
    assert "呼气相（本次未提供）" in html and "俯卧位（本次未提供）" in html
    answers = trace.arbitration_rounds[0].responses
    assert [a.query_id for a in answers] == [q["query_id"] for q in queries]
    for response, target in [(answers[0], "呼气相"), (answers[-1], "俯卧位")]:
        assert response.status == "limited_by_exam" and not response.supporting_fact_ids
        assert f"本次未提供{target}序列" in response.answer
    assert trace.metrics.ct_probes_pass1 == 5
    assert trace.metrics.ct_probes_pass2 == int(include_available)
    assert calls.count("sheet") == 1 + int(include_available)
    assert trace.metrics.recheck_calls_by_specialty.get("radiology", 0) == int(include_available)
    scan = trace.radiology_reading_latest.scan_info
    assert scan.expiratory_phase == scan.prone_scan == "not_provided"
    assert scan.inspiratory_phase == scan.supine_scan == "reviewed"
    if include_available:
        assert answers[1].supporting_fact_ids == ["CT7"]
    else:
        assert len(trace.arbitration_rounds) == 1
        assert trace.latest_opinions["radiology"] == trace.initial_opinions["radiology"]


@pytest.mark.parametrize("failure", ["open_ct_session", "run_ct_quant"])
def test_ct_preparation_failure_precedes_specialist_calls(monkeypatch, failure):
    import mdd_orchestrator.workflow as workflow

    started, closed = [], []
    session = _StubCTSession()
    session.close = lambda: closed.append(True)

    def fail(*args, **kwargs):
        raise ValueError("影像准备失败")

    monkeypatch.setattr(workflow, "open_ct_session", lambda *args, **kwargs: session)
    monkeypatch.setattr(workflow, failure, fail)
    for role in ("pulmonology", "rheumatology", "radiology"):
        monkeypatch.setattr(workflow, f"run_{role}_review", lambda *a, **kw: started.append(True))
    with pytest.raises(ValueError, match="影像准备失败"):
        run_mdd_workflow(
            case_views=_make_views(), retriever=_StubRetriever(), save_outputs=False,
            role_configs=_role_configs(), role_models=_ablation_models(),
        )
    assert not started
    assert closed == ([True] if failure == "run_ct_quant" else [])


def test_paired_workflow_rejects_changed_inputs_or_budget():
    from uuid import uuid4
    from mdd_orchestrator.workflow import PairedRun

    views = _make_views(has_hrct=False)
    with PairedRun(uuid4().hex) as paired:
        kwargs = dict(
            paired=paired, case_views=views, max_rounds=1, max_ct_probes=1, save_outputs=False,
            retriever=_StubRetriever(), role_configs=_role_configs(), role_models=_ablation_models(),
        )
        run_mdd_workflow(**kwargs, ablation_mode="A")
        shared, _ = run_mdd_workflow(**kwargs, ablation_mode="A+C")
        assert any(c.shared_from == "A" for c in shared.metrics.llm_calls)
        for change in ({"case_views": _make_views()}, {"max_rounds": 2}, {"max_ct_probes": 2}):
            with pytest.raises(ValueError, match="同一配对"):
                run_mdd_workflow(**{**kwargs, **change}, ablation_mode="A+B")


@pytest.mark.parametrize("with_b", [False, True])
def test_paired_c_first_keeps_c_state_and_cost_out_of_other_arms(with_b):
    from uuid import uuid4
    from mdd_orchestrator.workflow import PairedRun

    base = "A+B" if with_b else "A"
    with PairedRun(uuid4().hex) as paired:
        opts = dict(
            paired=paired, case_views=_make_views(has_hrct=False), max_rounds=1, save_outputs=False,
            retriever=_StubRetriever(), role_configs=_role_configs(), role_models=_ablation_models(),
        )
        with_c, _ = run_mdd_workflow(**opts, ablation_mode=base + "+C")
        assert with_c.gating_audit
        for branch, _ in paired.branches.values():
            assert branch.get("independent_assessment") is None
            assert branch["shared_state"].gating_audit is None
        other, _ = run_mdd_workflow(**opts, ablation_mode=base)
        assert other.gating_audit is None and other.merged_evidence == with_c.merged_evidence
        assert (other.falsification_result is not None) == with_b
        assert all("mechanism_c" not in call.label for call in other.metrics.llm_calls)
        if not with_b:
            assert not any(c.label.startswith("independent:") for c in other.metrics.llm_calls)
        altered = {**opts["role_configs"], "independent": LLMParams(model="different")}
        with pytest.raises(ValueError, match="独立评估配置"):
            run_mdd_workflow(**{**opts, "role_configs": altered}, ablation_mode="A+B+C")


@pytest.mark.parametrize("order", [
    ("A", "A+B", "A+C", "A+B+C"),
    ("A+B+C", "A+C", "A+B", "A"),
])
def test_paired_all_arms_share_only_equivalent_work_and_restore_without_resampling(tmp_path, order):
    from uuid import uuid4
    from mdd_orchestrator.workflow import PairedRun
    from mdd_orchestrator.reporter import read_published_trace

    pair_id = uuid4().hex
    journal = tmp_path / "calls"
    inputs = dict(
        case_views=_make_views(has_hrct=False), max_rounds=1,
        retriever=_StubRetriever(), role_configs=_role_configs(), role_models=_ablation_models(),
    )
    traces = {}
    for restore in (False, True):
        with PairedRun(pair_id) as paired:
            for mode in order:
                with checkpoint_calls(journal, mode=mode, private_labels=frozenset({"chair:evidence_gating", "reporter"})):
                    trace, folder = run_mdd_workflow(
                        **inputs, paired=paired, ablation_mode=mode,
                        output_dir=tmp_path / "results", save_outputs=not restore,
                    )
                if restore:
                    assert trace.metrics.new_llm_requests == 0
                    assert trace.decision.model_dump(exclude={"metrics"}) == traces[mode].decision.model_dump(exclude={"metrics"})
                    continue
                assert read_published_trace(folder, trace.case_id, mode) == trace
                assert trace.run_id == paired.run_id(mode)
                calls = trace.metrics.llm_calls
                private = [c for c in calls if c.label in ("chair:evidence_gating", "reporter")]
                assert len(private) == 2 and all(not c.shared_from for c in private)
                assert ("B" in mode) == bool(trace.falsification_result)
                assert ("C" in mode) == bool(trace.gating_audit)
                assert all("mechanism_b" not in c.label or "B" in mode for c in calls)
                assert all("mechanism_c" not in c.label or "C" in mode for c in calls)
                if mode == "A":
                    assert not any(c.label.startswith("independent:") for c in calls)
                traces[mode] = trace
    assert len({t.run_id for t in traces.values()}) == 4
    for t in traces.values():
        assert t.initial_opinions == traces["A"].initial_opinions
        assert [r for r in t.arbitration_rounds if r.round_source == "chair"] == traces["A"].arbitration_rounds
    for base in ("A", "A+B"):
        assert traces[base].merged_evidence == traces[base + "+C"].merged_evidence
        assert traces[base].falsification_result == traces[base + "+C"].falsification_result
    assert traces["A+B"].falsification_result.pre_review_opinions == traces["A"].latest_opinions

def test_ct_trace_export_removes_local_paths_without_changing_runtime_config():
    from mdd_orchestrator.workflow import _trace_ct_settings

    local = {"cache_dir": None, "weights_path": "/private/demo/model", "precision": "standard"}
    public = _trace_ct_settings(local)
    assert "private" not in str(public)
    assert public["cache_enabled"] is False
    assert public["precision"] == local["precision"]
    assert local["weights_path"] == "/private/demo/model"
    assert public == _trace_ct_settings(local)
    assert public["weights_path_id"] != _trace_ct_settings({**local, "weights_path": "/other"})["weights_path_id"]
