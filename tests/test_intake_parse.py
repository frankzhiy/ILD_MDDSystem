"""intake.parse 单元测试：校验 ild-record/3.1 确定性解析、脱敏、三态缺失与异常值保真。"""

from __future__ import annotations

import pytest

from intake.parse import parse_ild_record
from intake.run import resolve_case_id
from schemas.case_views import CaseInput
from tests.factories import make_ild_record_json


def test_parse_strips_registration_and_preserves_anomalous_lab_value() -> None:
    payload = make_ild_record_json(
        record_id="ILD-3041663F52E4",
        patient_name="白元占",
        registration_number="05440934",
        esr_raw="2413.5",
        esr_value=2413.5,
    )
    record = parse_ild_record(CaseInput(case_id="ILD-3041663F52E4", record_json=payload))
    dumped = record.model_dump_json()

    assert "白元占" not in dumped
    assert "05440934" not in dumped
    assert record.base_anchors.age == "64岁"
    assert record.base_anchors.sex == "男"
    assert any("2413.5 mm/h" in f.content for f in record.clinical_facts)
    assert any("HEp2-ANA 1:320" in f.content and f.polarity == "positive" for f in record.clinical_facts)
    assert any("PANCA 1:100，MPO阳性" in f.content and f.polarity == "positive" for f in record.clinical_facts)
    assert any("类风湿因子250IU/ml" in f.content for f in record.clinical_facts)


def test_parse_three_state_missing_excludes_inactive_and_optional_nulls() -> None:
    payload = make_ild_record_json()
    record = parse_ild_record(CaseInput(case_id="case_missing", record_json=payload))

    missing_joined = " | ".join(record.missing_fields)
    assert "肺功能" in missing_joined
    assert "lab.pathogen" in missing_joined
    # inactive 与未列入 missing 的选填 null 不得误报为缺失
    assert "pack_years" not in missing_joined
    assert "total_ige" not in missing_joined
    assert "ca125" not in missing_joined
    assert record.pathology_facts == []


def test_parse_pathology_only_when_biopsy_done_and_result_present() -> None:
    not_done = make_ild_record_json(biopsy_done=False, biopsy_result="不应提取")
    rec1 = parse_ild_record(CaseInput(case_id="c1", record_json=not_done))
    assert rec1.pathology_facts == []
    assert any(f.source_field == "biopsy.biopsy_done" and f.polarity == "negative" for f in rec1.clinical_facts)

    done_empty = make_ild_record_json(biopsy_done=True, biopsy_result="   ")
    rec2 = parse_ild_record(CaseInput(case_id="c2", record_json=done_empty))
    assert rec2.pathology_facts == []
    assert any("biopsy.biopsy_result" in item for item in rec2.missing_fields)

    done_valid = make_ild_record_json(biopsy_done=True, biopsy_result="TBLC 示非特异性间质性肺炎形态")
    rec3 = parse_ild_record(CaseInput(case_id="c3", record_json=done_valid))
    assert len(rec3.pathology_facts) == 1
    assert rec3.pathology_facts[0].fact_id == "B1"
    assert "TBLC 示非特异性间质性肺炎形态" in rec3.pathology_facts[0].content


def test_parse_rejects_unsupported_schema() -> None:
    payload = make_ild_record_json()
    payload["schema"] = "ild-record/2.0"
    with pytest.raises(ValueError, match="不支持的病例 JSON schema"):
        parse_ild_record(CaseInput(case_id="bad", record_json=payload))


@pytest.mark.parametrize("section,key", [("lab", "ana"), ("biopsy", "biopsy_done"), ("signs", "cyanosis")])
def test_string_false_does_not_become_a_positive_finding(section: str, key: str) -> None:
    payload = make_ild_record_json()
    payload["data"][section][key] = "false"
    with pytest.raises(ValueError, match="布尔值"):
        parse_ild_record(CaseInput(case_id="demo", record_json=payload))


def test_inactive_values_partial_lung_function_and_measurement_polarity() -> None:
    payload = make_ild_record_json(biopsy_done=True, biopsy_result="病理结果待回报")
    payload["data"]["lab"].update(pathogen="未检出", rheum_other="ANA阴性，其他待复核",
                                  esr=dict(raw="<0.2", operator="<", value=0.2))
    payload["missing"] = ["lung_function.dlco_value", "biopsy.biopsy_result"]
    payload["inactive"].append("complaint.chief_complaint")
    record = parse_ild_record(CaseInput(case_id="demo", record_json=payload))
    facts = {f.source_field: f for f in record.clinical_facts}
    assert facts["lab.pathogen"].polarity == "negative"
    assert facts["lab.rheum_other"].polarity == "neutral"
    assert facts["biopsy.biopsy_result"].polarity == "pending" and not record.pathology_facts
    assert len(record.missing_fields) == 1 and "dlco_value" in record.missing_fields[0]
    assert record.chief_complaint == ""
    assert facts["lab.esr"].measurement.model_dump() == payload["data"]["lab"]["esr"]
    assert "<0.2" in facts["lab.esr"].content and "<<" not in facts["lab.esr"].content


def test_registration_repeated_in_retained_content_stops_intake() -> None:
    payload = make_ild_record_json(patient_name="测试身份")
    payload["data"]["complaint"]["chief_complaint"] = "测试身份近来气促"
    with pytest.raises(ValueError, match="登记身份"):
        parse_ild_record(CaseInput(case_id="demo", record_json=payload))


def test_resolve_case_id_priority_and_ignores_patient_name() -> None:
    payload = make_ild_record_json(
        record_id="ILD-DB8C04317912",
        patient_name="张三",
        registration_number=" 10128866 ",
    )
    assert resolve_case_id(payload, case_id="OVERRIDE-01") == "OVERRIDE-01"
    assert resolve_case_id(payload) == "10128866"
    payload_no_reg = make_ild_record_json(
        record_id="ILD-DB8C04317912",
        patient_name="张三",
        registration_number="   ",
    )
    assert resolve_case_id(payload_no_reg) == "ILD-DB8C04317912"
    fallback_id = resolve_case_id({"data": {"registration": {"patient_name": "张三"}}})
    assert fallback_id.startswith("ILD-") and "张三" not in fallback_id


def test_non_thoracic_biopsy_preserved_without_lung_pathology():
    payload = make_ild_record_json(biopsy_done=True, biopsy_result="唾液腺活检可见淋巴细胞浸润")
    record = parse_ild_record(CaseInput(case_id="case_X", record_json=payload))
    assert record.pathology_facts == []
    assert [f.fact_id for f in record.clinical_facts if "唾液腺" in f.content] == ["B1"]


def test_missing_list_preserves_only_absent_measurements():
    data = make_ild_record_json()
    data["data"]["lung_function"].update(fvc_value=2.3, dlco_value=0)
    data["data"]["lab"].update(ana=False)
    data["missing"] += ["lab.ana", "lab.esr", "lung_function.fvc_value"]
    rec = parse_ild_record(CaseInput(case_id="partial", record_json=data))
    text = str(rec.missing_fields)
    assert "lung_function.*" not in text and "fvc_value" not in text and "dlco_value" not in text
    assert "tlc_value" in text and "lab.ana" not in text and "lab.esr" not in text
    assert any("FVC 2.3" in f.content and "DLCO 0" in f.content for f in rec.clinical_facts)


def test_pending_lab_and_age_with_unit_are_preserved():
    payload = make_ild_record_json()
    payload["data"]["demographics"]["age"] = "10个月"
    payload["data"]["lab"]["pathogen"] = "痰培养已送检"
    record = parse_ild_record(CaseInput(case_id="age", record_json=payload))
    assert record.base_anchors.age == "10个月"
    assert any(f.source_field == "lab.pathogen" and f.polarity == "pending" for f in record.clinical_facts)
