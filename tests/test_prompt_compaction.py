"""从合成请求还原字段，核对压缩与原有署名、临床及活动记录的边界。"""
import json

import pytest
from pydantic import ValidationError

from agents.specialist_runtime import clinical_record_json, format_prior_opinion
from mdd_orchestrator.chair import _serialize_gating_payload, compact_findings
from mdd_orchestrator.meta_final import WorkupRatification
from mdd_orchestrator.metacognition import _activity_input, _judgment
from schemas.metacognition import TeamState
from schemas.specialist_opinion import ObjectiveFinding
from tests.factories import decode_clinical_record
from tests.test_meta_final import _answer, _run, _state, _therapy
from tests.test_metacognition import _confirmed_test_model, _continue, run, task


@pytest.mark.parametrize("field", ["clinical_facts", "pathology_facts"])
def test_fact_rows_keep_polarity_location_and_measurement(field):
    data = {field: [
        dict(fact_id=f"F{i}", polarity=polarity, source_field=f"tests[{i}]", content="同名检查",
             measurement=None if i else dict(raw="<0.01", operator="<", value=0.01))
        for i, polarity in enumerate(["negative", "positive", "pending", "neutral"])
    ], "base_anchors": {"age": None, "sex": "女"}}
    sent = clinical_record_json(data)
    assert json.loads(sent)[field]["columns"] == list(data[field][0])
    assert decode_clinical_record(sent) == data


def _restore(table):
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def test_seen_findings_remain_numbered_and_explicit_clear_survives():
    def hook(result, data, messages, info):
        if "selected" in result and data["state"]["version"] == 1:
            return _continue(result, task())
        if "reviewed_stage" in result and data["version"] == 2:
            result["uptake"] = [dict(**row, effect="仍未核实") for row in data["required_uptake"]]
        return result

    trace = run(hook=hook, overrides={"pulmonology": _confirmed_test_model([], None)})
    item, = trace.metacognition.activities
    role = "pulmonology"
    before = item.prior_opinions[role]
    before.objective_findings = [
        ObjectiveFinding(dimension=f"部位{i}", finding="未见异常", supporting_fact_ids=[f"F{i}", "S1"],
                         cited_chunk_ids=[f"G{i}"]) for i in range(3)
    ]
    item.opinion_updates[role].objective_findings = []
    expected = [row.model_dump() for row in before.objective_findings]
    seen = _restore(json.loads(format_prior_opinion(before))["objective_findings"])
    assert seen == [dict(row, 序号=n) for n, row in enumerate(expected, 1)]
    change = _activity_input(item, {})["signed_changes"][role]
    assert _restore(change["before"]["objective_findings"]) == expected
    assert change["after"]["objective_findings"] == []
    expected[-1].pop("cited_chunk_ids")
    for rows in [expected, expected[:2]]:
        original = {"objective_findings": rows}
        assert compact_findings(original) is original


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_judgment_round_trip_and_final_scope(stage):
    shared, reviewed = _state(stage=stage)
    original = reviewed.model_dump()
    compact = _judgment(reviewed)
    assert "working_diagnosis" not in compact["synthesis"]
    restored = TeamState.model_validate({**compact, **{
        key: original[key] for key in ("facts", "source_ids", "source_groups")
    }})
    assert restored.model_dump() == reviewed.model_dump() == original
    if stage > 1:
        assert _serialize_gating_payload(shared)["merged_evidence"]["working_diagnosis"]
        different = reviewed.ordered_diagnoses[0].model_copy(update={"rationale": "不同原意"})
        assert _serialize_gating_payload(shared, ordered=[different])["merged_evidence"]["working_diagnosis"]
    if stage < 3:
        with pytest.raises(ValidationError, match="treatment_guidance"):
            WorkupRatification(reopen=None, treatment_guidance=_therapy())

    def respond(messages, info):
        schema = info.output_tools[0].parameters_json_schema
        assert ("TreatmentGuidance" in schema["$defs"]) == (stage == 3)
        if stage < 3:
            assert schema["properties"]["treatment_guidance"]["type"] == "null"
        return _answer({"reopen": "出现新依据，需重新综合"})

    assert _run(shared, reviewed, respond).reopen == "出现新依据，需重新综合"


@pytest.mark.parametrize("verify", [True, False])
def test_first_revision_and_actual_reply_expose_only_applicable_fields(verify):
    inspected = []

    def hook(result, data, messages, info):
        schema = info.output_tools[0].parameters_json_schema
        defs = schema["$defs"]
        if "reviewed_stage" in result:
            assert "working_diagnosis" not in defs["EvidenceSynthesis"]["properties"]
            received = verify and data["version"] == 2
            assert ("uptake" in schema["properties"]) == ("Uptake" in defs) == received
            if data["version"] == 2:
                result["limits"].append("首次记载不能证明暴露起点")
            if received:
                result["uptake"] = [dict(**row, effect="仍未核实") for row in data["required_uptake"]]
        if "findings" in result:
            first = data["before"] is None
            inspected.append(first)
            fields = defs["Finding"]["properties"]
            assert fields["status"]["enum"] == (["initial"] if first else ["unchanged", "changed", "unprocessed"])
            for key in ("relevance", "validity", "materiality"):
                assert (key in fields) == ("Criterion" in defs) == (not first)
        if "selected" in result and data["state"]["version"] == 1:
            if verify:
                return _continue(result, task())
            result.update(revision="不能将首次记载当作暴露起点", stop_reason="")
        return result

    run(hook=hook, overrides={"pulmonology": _confirmed_test_model([], None)})
    assert inspected == [True, False]
