"""专科评估输出结构定义。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schemas.case_views import CaseId

Specialty = Literal["radiology", "pulmonology", "rheumatology", "pathology"]
SupportStrength = Literal["strong", "moderate", "weak"]


class ReasoningItem(BaseModel):
    """临床推理过程中的单条有序分析。"""

    dimension: str = Field(description="本次分析围绕的临床线索或评估角度。")
    finding: str = Field(description="该维度下的临床分析与推论。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条推论的事实编号列表。",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条推论的指南片段编号（仅限本轮工具实际返回的片段）。",
    )


class DifferentialCandidate(BaseModel):
    """按支持度排序的候选鉴别诊断条目。"""

    diagnosis: str = Field(description="候选诊断或表型名称，使用标准化临床术语。")
    support_strength: SupportStrength = Field(description="支持强度：strong / moderate / weak。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支持该候选诊断的事实编号列表。",
    )
    against_or_limiting_points: list[str] = Field(
        default_factory=list,
        description="削弱、限制或不支持该候选诊断的客观线索。",
    )
    cross_specialty_dependencies: list[str] = Field(
        default_factory=list,
        description="该候选诊断最终成立或被推翻所依赖的他科验证条件。",
    )
    rationale: str = Field(description="综合支持理由与鉴别要点说明。")


class EvidenceGap(BaseModel):
    """本专科评估范围内缺失或待回报的检查与病史项。"""

    item: str = Field(description="本专科职责范围内缺失或待回报的检查或病史项。")
    reason_needed: str = Field(description="补齐该项证据如何帮助区分当前候选鉴别诊断。")
    is_pending: bool = Field(
        default=False,
        description="是否属于已送检待回报项；未查或未采集填 false。",
    )


class CrossSpecialtyQuery(BaseModel):
    """向其他专科发起的客观核查问题。"""

    target_specialty: Specialty = Field(description="目标专科：radiology / pulmonology / rheumatology / pathology。")
    question: str = Field(description="客观核查问题，不预设或诱导目标专科结论。")
    clinical_context: str = Field(description="发起该核查所依据的客观临床线索。")


class GuidelineCitation(BaseModel):
    """本轮指南检索实际返回并采信的文献引用。"""

    chunk_id: str = Field(description="必须来自本轮指南检索工具实际返回的片段编号。")
    document_name: str = Field(description="对应的指南文件名。")
    key_point: str = Field(description="本条指南片段在当前病例中的核心依据摘要。")


class SpecialistOpinion(BaseModel):
    """专科独立评估结果（仅覆盖诊断与进一步检查评估）。"""

    case_id: CaseId = Field(description="病例编号。")
    specialty: Specialty = Field(description="产出本评估意见的专科。")
    clinical_summary: str = Field(description="基于给定资料的本专科核心评估摘要。")
    reasoning_chain: list[ReasoningItem] = Field(
        default_factory=list,
        description="围绕当前病例实际线索与矛盾展开的结构化临床推理过程。",
    )
    differential_diagnoses: list[DifferentialCandidate] = Field(
        default_factory=list,
        description="按支持度由高到低排序的候选鉴别诊断列表；若现有证据不足以形成可靠候选，可仅保留宽泛方向或留空。",
    )
    evidence_gaps: list[EvidenceGap] = Field(
        default_factory=list,
        description="本专科职责范围内缺失或待回报的证据缺口，不包含由他科评估的资料。",
    )
    cross_specialty_queries: list[CrossSpecialtyQuery] = Field(
        default_factory=list,
        description="需要其他专科进一步核查的客观问题列表。",
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list,
        description="仅填写本轮指南检索工具真实返回并采信的指南引用。",
    )

    @model_validator(mode="after")
    def _reject_self_queries(self) -> SpecialistOpinion:
        for query in self.cross_specialty_queries:
            if query.target_specialty == self.specialty:
                raise ValueError(
                    f"cross_specialty_queries 不能指向本专科自身 ({self.specialty!r})"
                )
        return self
