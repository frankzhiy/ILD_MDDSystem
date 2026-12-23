"""从主持人定稿生成各报告共用的治疗段落。"""

from schemas.mdd_state import TreatmentGuidance


def treatment_lines(guidance: TreatmentGuidance, *, audit: bool = False) -> list[str]:
    lines = [guidance.core_strategy, guidance.pre_treatment_safety]
    if guidance.withholding_reason:
        lines.append(guidance.withholding_reason)
    for med in guidance.medications:
        scope = "参考方案，暂不可直接执行" if med.scope == "reference" else "个体化建议，须经临床复核"
        lines.extend([
            f"【{scope}】{med.drug}　{med.dose}，{med.route}，{med.frequency}，{med.duration}",
            med.rationale,
            med.adjustment,
        ])
        if med.safety_assessment:
            lines.append(med.safety_assessment)
        if med.missing_inputs:
            lines.append("待核实　" + "、".join(med.missing_inputs))
        if not audit:
            continue
        if med.supporting_fact_ids:
            lines.append("患者依据　" + "、".join(med.supporting_fact_ids))
        if med.dose_excerpt:
            lines.append(f"剂量依据　[{med.chunk_id}] {med.dose_excerpt}")
        else:
            lines.append(f"指南依据　[{med.chunk_id}]")
    lines.extend([
        guidance.supportive_and_comorbidity_care,
        guidance.monitoring_and_followup,
    ])
    return lines
