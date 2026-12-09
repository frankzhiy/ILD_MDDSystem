"""schemas/mdd_state.py：Stage 1–3 门控一致性校验与共享板契约测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas.mdd_state import (
    DiagnosticConclusion,
    GatingDecision,
    RecommendedWorkup,
    SharedMDDState,
)


def _workup() -> RecommendedWorkup:
    return RecommendedWorkup(
        item="薄层胸部 HRCT",
        priority="essential",
        purpose="评估肺间质病变形态学分布",
        expected_impact="区分 UIP 与 NSIP 等模式",
    )


def _conclusion(priority: str = "primary") -> DiagnosticConclusion:
    return DiagnosticConclusion(
        diagnosis="特发性肺纤维化",
        priority=priority,  # type: ignore[arg-type]
        support_strength="strong" if priority == "primary" else "weak",
        rationale="多学科证据支持",
        supporting_specialties=["radiology", "pulmonology"],
    )


def test_gating_decision_stage_1_rules() -> None:
    # Stage 1 允许空结论 + 至少 1 项最小必要补查
    valid_empty = GatingDecision(
        final_stage=1,
        stage_rationale="核心 HRCT 缺失，无法确立可靠候选方向。",
        conclusions=[],
        recommended_workups=[_workup()],
    )
    assert valid_empty.final_stage == 1

    # Stage 1 允许仅保留 secondary 弱待排方向
    valid_secondary = GatingDecision(
        final_stage=1,
        stage_rationale="核心基线缺失，仅保留初步待排线索。",
        conclusions=[_conclusion("secondary")],
        recommended_workups=[_workup()],
    )
    assert valid_secondary.conclusions[0].priority == "secondary"

    # Stage 1 禁止无补查或出现 primary 结论
    with pytest.raises(ValidationError, match="最小必要补查"):
        GatingDecision(
            final_stage=1,
            stage_rationale="缺证据",
            conclusions=[],
            recommended_workups=[],
        )

    with pytest.raises(ValidationError, match="primary"):
        GatingDecision(
            final_stage=1,
            stage_rationale="拒诊",
            conclusions=[_conclusion("primary")],
            recommended_workups=[_workup()],
        )


def test_gating_decision_stage_2_and_3_rules() -> None:
    with pytest.raises(ValidationError, match="候选诊断"):
        GatingDecision(
            final_stage=2,
            stage_rationale="缺候选",
            conclusions=[],
            recommended_workups=[_workup()],
        )

    with pytest.raises(ValidationError, match="下一步检查"):
        GatingDecision(
            final_stage=2,
            stage_rationale="缺检查",
            conclusions=[_conclusion("primary")],
            recommended_workups=[],
        )

    stage_2 = GatingDecision(
        final_stage=2,
        stage_rationale="需进一步补查",
        conclusions=[_conclusion("primary"), _conclusion("secondary")],
        recommended_workups=[_workup()],
    )
    assert len(stage_2.conclusions) == 2

    with pytest.raises(ValidationError, match="primary"):
        GatingDecision(
            final_stage=3,
            stage_rationale="无主要结论",
            conclusions=[_conclusion("secondary")],
            recommended_workups=[],
        )

    stage_3 = GatingDecision(
        final_stage=3,
        stage_rationale="多学科证据闭环",
        conclusions=[_conclusion("primary")],
        recommended_workups=[],
    )
    assert stage_3.final_stage == 3


def test_shared_mdd_state_defaults() -> None:
    state = SharedMDDState(case_id="03", active_specialties=["radiology", "pulmonology"])
    assert state.ablation_mode == "A"
    assert state.current_round == 0
    assert state.max_rounds == 2
