"""schemas/specialist_opinion.py：四科统一初评契约校验。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas.specialist_opinion import (
    CrossSpecialtyQuery,
    DifferentialCandidate,
    EvidenceGap,
    GuidelineCitation,
    ObjectiveFinding,
    OpinionUpdate,
    SpecialistOpinion,
)


def _make_valid_opinion() -> SpecialistOpinion:
    return SpecialistOpinion(
        case_id="03",
        specialty="pulmonology",
        clinical_summary="慢性纤维化性 ILD 基底上突发高热、休克与血小板减少，高度警惕感染驱动急性恶化。",
        objective_findings=[
            ObjectiveFinding(
                dimension="定临床时空轨道",
                finding="属于慢性纤维化性 ILD 基底上的急性恶化，需鉴别急性呼吸恶化与急性加重。",
                supporting_fact_ids=["P1", "P4", "S2"],
                cited_chunk_ids=["chk-ae-1"],
            )
        ],
        differential_diagnoses=[
            DifferentialCandidate(
                diagnosis="机会性或虫媒感染诱发的急性呼吸恶化",
                supporting_fact_ids=["P6", "S1", "S2", "S5"],
                against_or_limiting_points=["血、尿培养及常规病毒筛查阴性"],
                cross_specialty_dependencies=["需影像核查是否出现新发双肺磨玻璃或实变等 DAD 征象"],
                rationale="免疫抑制背景加林地户外暴露，伴高热、血小板骤降与 CRP 显著升高。",
            )
        ],
        evidence_gaps=[
            EvidenceGap(
                item="支气管镜及 BALF 病原学/细胞分类",
                reason_needed="用于明确是否存在隐匿机会性感染并区分感染性肺炎与特发型急性加重。",
                is_pending=False,
            )
        ],
        cross_specialty_queries=[
            CrossSpecialtyQuery(
                target_specialty="radiology",
                question="请核查本次 HRCT 在原有纤维化基础上是否出现新发双肺磨玻璃影、实变或小叶中心结节。",
                clinical_context="慢性纤维化性 ILD 基底伴近 2 天高热及吸氧需求增加。",
            )
        ],
        cited_guidelines=[
            GuidelineCitation(
                chunk_id="chk-ae-1",
                document_name="026_纤维化性间质性肺疾病急性加重：国际工作组报告.pdf",
                key_point="需区分非 DAD 的急性呼吸恶化（ARW）与触发型或特发型 AE-fILD。",
            )
        ],
    )


def test_specialist_opinion_round_trip_json() -> None:
    opinion = _make_valid_opinion()
    restored = SpecialistOpinion.model_validate_json(opinion.model_dump_json())
    assert restored == opinion


def test_invalid_specialty_and_support_strength_rejected() -> None:
    payload = _make_valid_opinion().model_dump()
    payload["specialty"] = "cardiology"
    with pytest.raises(ValidationError):
        SpecialistOpinion.model_validate(payload)

    payload_strength = _make_valid_opinion().model_dump()
    payload_strength["differential_diagnoses"][0]["support_strength"] = "certain"
    with pytest.raises(ValidationError):
        SpecialistOpinion.model_validate(payload_strength)


def test_cross_specialty_query_targeting_self_rejected() -> None:
    payload = _make_valid_opinion().model_dump()
    payload["cross_specialty_queries"].append(
        {
            "target_specialty": "pulmonology",
            "question": "自我核查暴露史",
            "clinical_context": "测试自指拦截",
        }
    )
    with pytest.raises(ValidationError, match="不能指向本专科自身"):
        SpecialistOpinion.model_validate(payload)


def test_sparse_case_allows_empty_differential_diagnoses() -> None:
    opinion = SpecialistOpinion(
        case_id="sparse_01",
        specialty="pulmonology",
        clinical_summary="现有资料仅提示慢性咳嗽，缺乏起病时间轴、暴露史与肺功能检查，暂不足以形成具体鉴别排序。",
        evidence_gaps=[
            EvidenceGap(
                item="起病时长、既往吸烟与暴露史及肺功能测定",
                reason_needed="用于建立基础评估方向并区分已知病因与特发性病变。",
            )
        ],
    )
    assert opinion.differential_diagnoses == []
    assert not hasattr(opinion, "confirmed_evidences")


@pytest.mark.parametrize("coexisting", [False, True])
def test_recheck_preserves_explicit_null_preference(coexisting):
    prior = _make_valid_opinion()
    revised = OpinionUpdate(
        differential_diagnoses=[dict(diagnosis=d, rationale="待鉴别") for d in ("甲", "乙")],
        comparisons=[dict(left="甲", right="乙", preferred=None, coexisting=coexisting,
                          unresolved=[] if coexisting else ["需补充观察"],
                          left_ids=["S1"], right_ids=["S2"], rationale="各有依据", reconsider_if="新证据")],
    ).apply(prior)
    pair, = revised.comparisons
    assert pair.preferred is None and pair.coexisting is coexisting


def test_recheck_replaces_only_retracted_observations_and_preserves_evidence():
    prior = _make_valid_opinion()
    assert OpinionUpdate().apply(prior) == prior
    retained = ObjectiveFinding(dimension="体温", finding="体温升高", supporting_fact_ids=["S2"])
    prior.objective_findings.append(retained)
    prior.differential_diagnoses[0].opposing_fact_ids=["P7"]
    replacement = ObjectiveFinding(dimension="化验", finding="复核为阴性", supporting_fact_ids=["P1"])
    revised = OpinionUpdate(
        clinical_summary="需复评感染可能。",
        withdrawn_findings=[1],
        objective_findings=[replacement], evidence_gaps=[],
    ).apply(prior)
    assert revised.objective_findings == [retained, replacement]
    assert not revised.evidence_gaps and prior.evidence_gaps
    assert revised.cited_guidelines == prior.cited_guidelines
    assert revised.differential_diagnoses[0].opposing_fact_ids == ["P7"]
    assert prior.clinical_summary != revised.clinical_summary
