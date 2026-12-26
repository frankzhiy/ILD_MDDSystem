"""专科评估输出结构定义。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, model_validator

from schemas.case_views import CaseId
from schemas.comparison import PairComparison, check_pairs, check_pattern_question
from schemas.radiology_reading import PatternCandidate, validate_pattern_candidates

Specialty = Literal["radiology", "pulmonology", "rheumatology", "pathology"]


class ObjectiveFinding(BaseModel):
    """可独立复核的单项客观发现。"""

    dimension: str = Field(description="单一观察对象及其部位或检验项目。")
    finding: str = Field(
        description="一项客观所见或检查局限，不含诊断、解释及他科转述。"
    )
    supporting_fact_ids: list[str] = Field(
        min_length=1,
        description="支撑本条发现的事实编号列表。",
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="支撑本条发现的指南片段编号（仅限本轮工具实际返回的片段）。",
    )

    @property
    def statement(self) -> str:
        return f"{self.dimension}　{self.finding}".strip()


class DifferentialCandidate(BaseModel, extra="forbid"):
    """按已核对的鉴别依据排序的候选鉴别诊断条目。"""

    diagnosis: str = Field(description="候选诊断或表型的简短规范名称，供逐对比较原样引用。依据、假设及未定细节分列在理由和局限中。")
    supporting_fact_ids: list[str] = Field(
        default_factory=list,
        description="支持该候选诊断的事实编号列表。",
    )
    opposing_fact_ids: list[str] = Field(
        default_factory=list, description="削弱本候选的已知事实编号。"
    )
    against_or_limiting_points: list[str] = Field(
        default_factory=list,
        description="削弱、限制或不支持该候选诊断的客观线索。",
    )
    cross_specialty_dependencies: list[str] = Field(
        default_factory=list,
        description="该候选诊断最终成立或被推翻所依赖的他科验证条件。",
    )
    rationale: str = Field(description="用一句话概括决定该判断的依据。")


class EvidenceGap(BaseModel):
    """本专科评估范围内缺失或待回报的检查与病史项。"""

    item: str = Field(description="本专科职责范围内缺失或待回报的检查或病史项。")
    reason_needed: str = Field(description="补齐该项证据如何帮助区分当前候选鉴别诊断。")
    pending_fact_id: str | None = Field(default=None, description="仅在途检查填写，须引用本次材料标记为待回报的事实编号。")
    is_pending: bool = Field(
        default=False,
        description="是否属于已送检待回报项；未查或未采集填 false。",
    )


class CrossSpecialtyQuery(BaseModel):
    """向其他专科发起的客观核查问题。"""

    target_specialty: Specialty = Field(
        description="目标专科：radiology / pulmonology / rheumatology / pathology。"
    )
    question: str = Field(description="客观核查问题，不预设结论。向影像科只问部位、分布或具体征象，省略模式名称和编号。候选取舍由团队处理。")
    clinical_context: str = Field(description="发起该核查所依据的客观临床线索。")


class GuidelineCitation(BaseModel):
    """本轮指南检索实际返回并采信的文献引用。"""

    chunk_id: str = Field(description="采用本次已提供且支持该判断的真实指南片段编号。")
    document_name: str = Field(default="", description="文件名由程序按片段原文回填。")
    key_point: str = Field(description="本条指南片段在当前病例中的核心依据摘要。")


class SpecialistOpinion(BaseModel, extra="forbid"):
    """专科独立评估结果（仅覆盖诊断与进一步检查评估）。"""

    case_id: CaseId = Field(description="病例编号。")
    specialty: Specialty = Field(description="产出本评估意见的专科。")
    clinical_summary: str = Field(
        min_length=1,
        description="直接写入病历的一句专科意见。用一处有鉴别价值的发现说明最倾向的诊断，约四十字。所见的具体性质与变化仅写实际记录能确认的部分。详细数据、鉴别及检查建议另列。",
    )
    objective_findings: list[ObjectiveFinding] = Field(
        default_factory=list,
        description="逐项记录确认的关键发现、反证、重要阴性及检查局限。没有来源的缺项另列，无所见时留空。",
    )
    differential_diagnoses: list[DifferentialCandidate] = Field(
        default_factory=list,
        description="按鉴别证据排序的候选鉴别诊断列表；若现有证据不足以形成可靠候选，可仅保留宽泛方向或留空。",
    )
    comparisons: list[PairComparison] = Field(default_factory=list, description="多个鉴别诊断按原名逐对比较，包含并存和未决解释。")
    pattern_candidates: list[PatternCandidate] = Field(
        default_factory=list, max_length=3, description="仅影像科初评填写，按初始顺序依次编号 P1、P2、P3，勿补足空位。"
    )
    pattern_comparisons: list[PairComparison] = Field(default_factory=list, description="初评模式按编号逐对比较，混合模式是一项。")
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

    @property
    def pattern_map(self) -> dict[str, PatternCandidate]:
        return {f"P{i}": c for i, c in enumerate(self.pattern_candidates, 1)}

    @model_validator(mode="after")
    def _validate_opinion(self) -> SpecialistOpinion:
        if self.pattern_candidates and self.specialty != "radiology":
            raise ValueError("只有影像科可提名影像模式")
        validate_pattern_candidates(self.pattern_candidates)
        check_pairs([d.diagnosis for d in self.differential_diagnoses], self.comparisons)
        check_pairs(list(self.pattern_map), self.pattern_comparisons)
        if any(p.coexisting for p in self.pattern_comparisons):
            raise ValueError("不能通过并存解释拼接新模式")
        for query in self.cross_specialty_queries:
            if query.target_specialty == "radiology" and self.specialty != "radiology":
                # 专科独立建议信息需求，不向尚未看到的影像提名模式。
                check_pattern_question(query.question, ())
            if query.target_specialty == self.specialty:
                raise ValueError(
                    f"cross_specialty_queries 不能指向本专科自身 ({self.specialty!r})"
                )
        return self


class OpinionUpdate(BaseModel):
    """复核只传变化。诊断按当前优先级提交变更后的候选，保留未受影响的候选。"""

    clinical_summary: str | None = Field(
        default=None, min_length=1, description="仅在意见改变时更新本科署名。用一句自然的病历用语交代目前判断及决定性依据，约四十字。细节与变化须有实际记录支持。核查经过、鉴别排序与检查建议另列。"
    )
    objective_findings: list[ObjectiveFinding] = Field(
        default_factory=list,
        description="仅新增和更正的客观发现。更正须同步撤回原条目。",
    )
    withdrawn_findings: list[PositiveInt] = Field(
        default_factory=list, description="本轮撤回的旧发现序号，沿用输入中的序号。"
    )
    differential_diagnoses: list[DifferentialCandidate] | None = Field(
        default=None, description="仅鉴别改变时提供新的有序候选列表，包括仍保留的候选。"
    )
    comparisons: list[PairComparison] | None = Field(default=None, description="鉴别变化时同时提供完整的逐对比较。")
    evidence_gaps: list[EvidenceGap] | None = Field(
        default=None, description="仅缺口改变时提供更新后的本专科缺口列表。"
    )
    cross_specialty_queries: list[CrossSpecialtyQuery] | None = Field(
        default=None, description="仅问题改变时提供现存问题列表。"
    )
    cited_guidelines: list[GuidelineCitation] = Field(
        default_factory=list, description="新采信的指南引用。"
    )

    def apply(self, prior: SpecialistOpinion) -> SpecialistOpinion:
        # 只有顶层的 None 表示沿用原意见。逐对比较中的 preferred=None 是明确的未分胜负。
        fields = {
            key: value for key, value in self
            if value is not None and key not in {"withdrawn_findings", "objective_findings", "cited_guidelines"}
        }
        if self.differential_diagnoses is not None and self.comparisons is None:
            fields["comparisons"] = []
        kept = [
            f
            for i, f in enumerate(prior.objective_findings, 1)
            if i not in self.withdrawn_findings
        ]
        findings = {
            (f.dimension, f.finding, tuple(f.supporting_fact_ids)): f
            for f in [*kept, *self.objective_findings]
        }
        citations = {
            c.chunk_id: c for c in [*prior.cited_guidelines, *self.cited_guidelines]
        }
        return SpecialistOpinion.model_validate(
            {
                **prior.model_dump(),
                **fields,
                "objective_findings": list(findings.values()),
                "cited_guidelines": list(citations.values()),
            }
        )
