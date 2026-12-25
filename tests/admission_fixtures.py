"""构造合成病例的单病因准入记录，无外部资料。"""
from schemas.admission import Stage3Assessment


def assessment(diagnosis: str, fact_id: str, *, pending=(), gaps=()) -> Stage3Assessment:
    """pending 传在途编号，gaps 传真实缺口原项目名。此处只构造不影响主诊断的缺口。"""
    return Stage3Assessment.model_validate({
        "cases": [{
            "diagnosis": diagnosis,
            "basis": "本合成情境以记录中可定位的特征为必要条件。",
            "applicability": "该记录在本次观察时点已经取得，覆盖所判断的病程。",
            "applicability_fact_ids": [fact_id],
            "any_of": [{"all_of": [{
                "criterion": f"记录中有支持{diagnosis}的特征",
                "required": "present",
                "observed": "present",
                "fact_ids": [fact_id],
            }]}],
        }],
        "gaps": [
            dict(source=source, item=item, impact="noncritical", reason="仅影响随访安排，不改变已核实的判据。")
            for source, items in (("pending", pending), ("missing", gaps)) for item in items
        ],
    })
