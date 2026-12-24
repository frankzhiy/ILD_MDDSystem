"""按轮次连接派发与回执。只把已核对原文和来源的派生提问视为转发。"""

import json

from schemas.mdd_state import SharedMDDState


def replies(state: SharedMDDState):
    sources = {}
    seen = set()
    for rnd in state.arbitration_rounds:
        answers = {(r.query_id, r.target_specialty): r for r in rnd.responses}
        if len(answers) != len(rnd.responses):
            raise ValueError("同一轮次存在重复答复")
        for q in rnd.dispatched_queries:
            answer = answers.pop((q.query_id, q.target_specialty), None)
            if answer is None:
                raise ValueError("复核问题未收到目标专科回执")
            key = f"r{rnd.round_index}.{q.query_id}"
            if key in seen:
                raise ValueError("复核问题编号重复")
            seen.add(key)
            origin = None
            if q.target_specialty in ("pulmonology", "rheumatology") and q.objective_context:
                try:
                    body = json.loads(q.objective_context)
                except ValueError:
                    body = None
                if isinstance(body, dict):
                    ref = body.get("来源问题")
                    for source_key, source, reply in reversed(sources.get(str(ref), [])):
                        if (
                            source.target_specialty in q.source_specialties
                            and source.question == body.get("核查内容")
                            and reply.answer == body.get("答复")
                            and reply.status == body.get("结论")
                            and reply.supporting_fact_ids == body.get("依据")
                        ):
                            origin = source_key
                            break
            if q.target_specialty in ("radiology", "pathology"):
                sources.setdefault(q.query_id, []).append((key, q, answer))
            yield key, q, answer, origin
        if answers:
            raise ValueError("出现未派发的复核答复")
