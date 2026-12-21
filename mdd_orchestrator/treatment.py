"""从主持人定稿生成各报告共用的治疗段落。"""

from schemas.mdd_state import TreatmentGuidance


def treatment_lines(guidance: TreatmentGuidance) -> list[str]:
    lines = [f"治疗方向　{guidance.core_strategy}", f"安全核查　{guidance.pre_treatment_safety}"]
    if guidance.withholding_reason:
        lines.append(f"暂不列出药物方案　{guidance.withholding_reason}")
    for med in guidance.medications:
        scope = "参考方案，暂不可直接执行" if med.scope == "reference" else "个体化建议，须经临床复核"
        lines.extend([
            f"【{scope}】{med.drug}　{med.dose}，{med.route}，{med.frequency}，{med.duration}",
            f"选择依据与启动条件　{med.rationale}",
            f"调整与停药　{med.adjustment}",
        ])
        if med.safety_assessment:
            lines.append(f"个体安全核查　{med.safety_assessment}")
        if med.missing_inputs:
            lines.append("待核实　" + "、".join(med.missing_inputs))
        if med.supporting_fact_ids:
            lines.append("患者依据　" + "、".join(med.supporting_fact_ids))
        if med.dose_excerpt:
            lines.append(f"剂量依据　[{med.chunk_id}] {med.dose_excerpt}")
        else:
            lines.append(f"指南依据　[{med.chunk_id}]")
    lines.extend([
        f"支持与合并症管理　{guidance.supportive_and_comorbidity_care}",
        f"监测与随访　{guidance.monitoring_and_followup}",
    ])
    return lines
