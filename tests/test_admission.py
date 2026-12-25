"""合成判断与患者事实。只校验准入，不调模型、检索或治疗流程。"""
from types import SimpleNamespace

import pytest

from schemas.admission import (
    Alternative, Condition, DiagnosticRoute, Rebuttal, Resolution, Stage3Assessment, validate_admission,
)
from schemas.comparison import PairComparison, validate_diagnoses
from tests.admission_fixtures import assessment


def conclusion(name="甲", fid="F1", priority="primary"):
    return SimpleNamespace(diagnosis=name, priority=priority, supporting_fact_ids=[fid])


def validate(record, diagnoses=None, **context):
    context.setdefault("facts", {"F1": "有甲特征", "F2": "有乙特征", "F3": "实测未见丙"})
    validate_admission(3, record, [conclusion()] if diagnoses is None else diagnoses, **context)


def test_only_stage3_needs_proof_for_each_primary():
    proof = assessment("甲", "F1")
    for stage in (1, 2):
        validate_admission(stage, None, [])
        with pytest.raises(ValueError, match="仅 Stage 3"):
            validate_admission(stage, proof, [conclusion()])
    with pytest.raises(ValueError, match="admission"):
        validate(None)
    with pytest.raises(ValueError, match="主要病因"):
        validate(proof, [conclusion(priority="phenotype")])
    with pytest.raises(ValueError, match="每项主要诊断"):
        validate(proof, [conclusion(), conclusion("乙", "F2")])
    validate(proof, [conclusion(), conclusion("病变", "F2", "phenotype")])


@pytest.mark.parametrize("field", ["cases", "any_of", "all_of", "criterion", "basis",
                                    "applicability", "applicability_fact_ids", "fact_ids", "admitted"])
def test_no_vacuous_paths_or_self_rating(field):
    data = assessment("甲", "F1").model_dump()
    case = data["cases"][0]
    route = case["any_of"][0]
    term = route["all_of"][0]
    obj = next((r for r in (data, case, route, term) if field in r), data)
    obj[field] = True if field == "admitted" else " " if isinstance(obj[field], str) else []
    with pytest.raises(ValueError):
        Stage3Assessment.model_validate(data)


@pytest.mark.parametrize("state", ["limited", "unknown", "pending", "present"])
def test_and_requires_actual_exclusion_another_or_route_may_suffice(state):
    proof = assessment("甲", "F1")
    path = proof.cases[0].any_of[0]
    path.all_of.append(Condition(criterion="有丙", required="excluded", observed=state,
                                 fact_ids=["F2"] if state == "present" else []))
    with pytest.raises(ValueError, match="必要条件"):
        validate(proof)
    proof.cases[0].any_of.append(DiagnosticRoute(all_of=[path.all_of[0]]))
    validate(proof)
    proof.cases[0].any_of.pop()
    path.all_of[-1] = Condition(criterion="有丙", required="excluded", observed="excluded", fact_ids=["F3"])
    validate(proof, polarities={"F3": "negative"})
    with pytest.raises(ValueError, match="极性"):
        validate(proof, polarities={"F3": "positive"})


def test_no_positive_anchor_from_exclusions_other_diagnoses_or_nonpatient_sources():
    proof = assessment("甲", "F1")
    condition = proof.cases[0].any_of[0].all_of[0]
    condition.required = condition.observed = "excluded"
    with pytest.raises(ValueError, match="正向"):
        validate(proof)
    condition.required = condition.observed = "present"
    condition.fact_ids = ["F2"]
    with pytest.raises(ValueError, match="正向"):
        validate(proof)
    condition.fact_ids = ["指南1"]
    with pytest.raises(ValueError, match="本版"):
        validate(proof, guidelines={"指南1"})
    condition.fact_ids = ["F1"]
    proof.cases[0].guideline_ids = ["指南1"]
    with pytest.raises(ValueError, match="指南"):
        validate(proof, guidelines=set())
    validate(proof, guidelines={"指南1"})


@pytest.mark.parametrize("status", ["negative", "pending", "unknown", "limited_by_exam", "not_recorded"])
def test_case_record_blocks_fictitious_positive(status):
    with pytest.raises(ValueError):
        validate(assessment("甲", "F1"), polarities={"F1": status})


def test_repeated_sources_cannot_supply_independent_evidence():
    proof = assessment("甲", "F1")
    term = proof.cases[0].any_of[0].all_of[0]
    term.min_sources = 2
    term.fact_ids = ["F1", "F2"]
    with pytest.raises(ValueError, match="必要条件"):
        validate(proof, source_groups={"F1": "同次检查", "F2": "同次检查"})
    validate(proof, source_groups={"F1": "检查一", "F2": "检查二"})


def test_counterevidence_cannot_be_omitted_self_justifying_or_duplicated():
    proof = assessment("甲", "F1")
    objections = proof.cases[0].counterevidence
    with pytest.raises(ValueError, match="反证"):
        validate(proof, opposing={"甲": ["F2"]})
    objections.append(Rebuttal(fact_id="F2", fact_ids=["F2"], explanation="原反证"))
    with pytest.raises(ValueError, match="反证以外"):
        validate(proof, opposing={"甲": ["F2"]})
    objections[0].fact_ids = ["F3"]
    validate(proof, opposing={"甲": ["F2"]})
    objections.append(objections[0])
    with pytest.raises(ValueError, match="重复"):
        validate(proof, opposing={"甲": ["F2"]})


def test_rival_requires_the_actual_differentiator_not_a_tie_or_its_reverse():
    proof = assessment("甲", "F1")
    diagnoses = [conclusion(), conclusion("乙", "F2", "secondary")]
    with pytest.raises(ValueError, match="竞争"):
        validate(proof, diagnoses, rivals={"甲": ["乙"]})
    rival = Alternative(diagnosis="乙", relation="disfavored", fact_ids=["F1"], explanation="甲能解释该特征。")
    proof.cases[0].alternatives.append(rival)
    for comparisons in ({}, {("乙", "甲"): ["F1"]}, {("甲", "乙"): []}, {("甲", "乙"): ["F3"]}):
        with pytest.raises(ValueError, match="区分"):
            validate(proof, diagnoses, comparisons=comparisons)
    validate(proof, diagnoses, comparisons={("甲", "乙"): ["F1"]})
    rival.relation, rival.fact_ids = "coexisting", ["F2"]
    with pytest.raises(ValueError, match="并存"):
        validate(proof, diagnoses, coexisting=set(), comparisons={})
    validate(proof, diagnoses, coexisting={("乙", "甲")}, comparisons={})


def test_pending_and_missing_checked_separately_from_treatment_safety():
    proof = assessment("甲", "F1", pending=["L"], gaps=["安全基线"])
    proof.gaps[-1].impact = "treatment"
    known = dict(pending={"L": "随访记录待回报"}, gaps=[SimpleNamespace(item="安全基线")])
    validate(proof, **known)
    for changed in ({"pending": ["L", "M"]}, {"gaps": []}):
        with pytest.raises(ValueError, match="逐项对应"):
            validate(proof, **(known | changed))
    proof.gaps[0].impact = "diagnosis"
    with pytest.raises(ValueError, match="决定性"):
        validate(proof, **known)
    with pytest.raises(ValueError, match="在途"):
        validate(assessment("甲", "F1", pending=["F1"]), pending=["F1"])


def test_relative_advantage_alone_never_satisfies_absolute_admission():
    diagnoses = [conclusion(), conclusion("乙", "F2", "secondary")]
    pairs = [PairComparison(left="甲", right="乙", preferred="甲", left_ids=["F1"],
                            rationale="能解释已见特征。", reconsider_if="核对其他来源。")]
    proof = assessment("甲", "F1")
    proof.cases[0].alternatives = [Alternative(
        diagnosis="乙", relation="disfavored", fact_ids=["F1"], explanation="相对优先。")]
    validate_diagnoses(3, diagnoses, pairs, {}, proof, facts={"F1", "F2"})
    proof.cases[0].any_of[0].all_of.append(Condition(
        criterion="有另一必要表现", required="present", observed="unknown", fact_ids=[]))
    with pytest.raises(ValueError, match="必要条件"):
        validate_diagnoses(3, diagnoses, pairs, {}, proof, facts={"F1", "F2"})


def test_recheck_rejects_empty_or_invisible_anchors_even_after_mutation():
    proof = assessment("甲", "F1")
    with pytest.raises(ValueError, match="可见内容"):
        validate(proof, facts={"F1": " "})
    proof.cases[0].any_of[0].all_of.clear()
    with pytest.raises(ValueError):
        validate(proof)


def test_conflict_status_alone_cannot_establish_resolution():
    proof = assessment("甲", "F1")
    conflict = SimpleNamespace(conflict_id="C", resolved=False, is_core=False)
    validate(proof, conflicts=[conflict])
    conflict.is_core = True
    with pytest.raises(ValueError, match="未解核心"):
        validate(proof, conflicts=[conflict])
    conflict.resolved = True
    with pytest.raises(ValueError, match="已消解"):
        validate(proof, conflicts=[conflict])
    proof.resolutions.append(Resolution(conflict_id="C", fact_ids=["无效编号"], explanation="实测未见丙。"))
    with pytest.raises(ValueError, match="本版"):
        validate(proof, conflicts=[conflict])
    proof.resolutions[0].fact_ids = ["F3"]
    validate(proof, conflicts=[conflict])
