"""完全离线的模型边界。回调看到 Pydantic AI 实际发送的提示词、工具和参数。"""
import json

from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from tests.test_mdd_orchestrator_workflow import _specialist_model

WORKUP = dict(item="复核暴露史", priority="essential", purpose="确认时间关系",
              expected_impact="评估暴露与症状的关联", feasibility_note="患者可配合时问诊")


def synthesis():
    return dict(focus="I1", issues=[dict(id="I1", question="起点能否确认", affects=["病因排序"],
                                          status="open", reason="首次记载不代表起点")],
                synthesis={}, ordered_diagnoses=[], reviewed_stage=1,
                plan_if_stop="病因尚未确定，暴露与症状的先后尚需核实。", action_items=[WORKUP["item"]],
                limits=["起点未知"], update_reason="尚缺可靠时间关系")


def models(hook=None, *, has_hrct=False):

    def respond(messages, info):
        tool = info.output_tools[0]
        fields = tool.parameters_json_schema["properties"]
        raw = next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        data = json.loads(raw)
        if "reviewed_stage" in fields:
            result = synthesis()
        elif "findings" in fields:
            result = dict(goal_check="目标相关", stop_check="保留未知",
                          findings=[dict(id="F1", issue_id="I1", change="尚待核实",
                                        status="initial" if data.get("before") is None else "unchanged",
                                        sources=["S1"], risks=[], obstacle="史料有限",
                                        remaining_sources=[], needs_response=False)])
        elif "selected" in fields:
            result = dict(selected=[], rationale="可用信息已尽", stop_reason="需外部资料")
            if "options" in fields:
                result.update(options=[], if_stop="仍需复核时间关系")
            if "responses" in fields:
                result.update(responses=[])
        elif "reopen" in fields:
            result = dict(reopen=None, recommended_workups=[WORKUP], treatment_guidance=None)
        elif "final_stage" in fields:
            result = dict(final_stage=1, stage_rationale="暂未确认病因。", conclusions=[], recommended_workups=[WORKUP])
        elif "established_phenotype" in fields:
            result = dict(established_phenotype=None)
        elif "dispatched_queries" in fields:
            result = dict(dispatched_queries=[], chair_notes="讨论完成")
        else:
            result = None
        if hook:
            result = hook(result, data, messages, info)
        if result is None:
            raise AssertionError(list(fields))
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=result)])

    specialists = {s: _specialist_model(s, has_hrct=has_hrct) for s in ("radiology", "pulmonology", "rheumatology")}
    return {**specialists, "chair": FunctionModel(respond), "independent": FunctionModel(respond)}
