"""测试共用的数据构造器。"""

from __future__ import annotations

from schemas.case_views import (
    BaseAnchors,
    ClinicalFact,
    IntakeRecord,
)


def make_intake(
    case_id: str = "case_16",
    *,
    prior_imaging_facts: list[ClinicalFact] | None = None,
    pathology_facts: list[ClinicalFact] | None = None,
) -> IntakeRecord:
    """构造一条结构完整的 IntakeRecord，用于投影与抽取测试。"""
    return IntakeRecord(
        case_id=case_id,
        base_anchors=BaseAnchors(age="47岁", sex="女", bmi=None),
        prior_imaging_facts=prior_imaging_facts or [],
        pulmonology_facts=[
            ClinicalFact(
                fact_id="P1",
                content="肺功能：FVC占预计值94.8%，DLCO占预计值33.8%，限制性通气功能障碍伴弥散重度减退",
                polarity="positive",
                source_quote="肺功能检查...DLCO占预计值%为33.8%",
            ),
        ],
        rheumatology_facts=[
            ClinicalFact(
                fact_id="R1",
                content="既往存在雷诺现象5年",
                polarity="positive",
                source_quote="既往存在雷诺现象5年",
            ),
            ClinicalFact(
                fact_id="R2",
                content="肌炎抗体谱：抗EJ阳性、抗SSA/Ro52kD阳性",
                polarity="positive",
                source_quote="肌炎抗体谱：抗EJ阳性、抗SSA/R52kD阳性",
            ),
        ],
        shared_clinical_facts=[
            ClinicalFact(
                fact_id="S1",
                content="ESR 89 mm/1h，CRP 16.6 mg/L",
                polarity="positive",
                source_quote="红细胞沉降率为89 mm/1 h。C-反应蛋白16.6 mg/L",
            ),
        ],
        pathology_facts=pathology_facts or [],
        chief_complaint_brief="47岁女性，活动后胸闷气促半年，慢性起病",
        pathology_sampling_context="右肺下叶基底段TBLB" if pathology_facts else None,
    )
