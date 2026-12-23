"""临床会诊纪要与会诊产物落盘。"""

from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    managed_specialist_model,
    resolve_effective_max_steps,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.html_renderer import render_mdd_html
from mdd_orchestrator.treatment import treatment_lines
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.specialist_opinion import SpecialistOpinion, Specialty

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"
_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "narrative_report.md"

_SPECIALTY_LABELS: dict[Specialty, str] = {
    "radiology": "影像科",
    "pulmonology": "呼吸科",
    "rheumatology": "风湿免疫科",
    "pathology": "病理科",
}


class NarrativeDraft(BaseModel):
    assessment: str = Field(
        min_length=1,
        description="会诊的综合判断。用一个短段落交代当前结论、关键依据和影响处理的分歧。",
    )


def generate_narrative_report(
    decision_core: MDDDecision,
    *,
    latest_opinions: dict[Specialty, SpecialistOpinion],
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> str:
    """仅综合已定稿的临床判断。各专科署名意见、检查和用药沿用原文。"""
    opinions = {
        _SPECIALTY_LABELS[k]: op.clinical_summary for k, op in latest_opinions.items()
    }
    phenotype = next(
        (c for c in decision_core.conclusions if c.priority == "phenotype"), None
    )
    lead = f"现有证据支持{phenotype.diagnosis}。" if phenotype else ""
    payload = {
        "已写入的首句": lead,
        "影像模式": decision_core.working_pattern,
        "病变依据": phenotype.rationale if phenotype else None,
        "判定局限": phenotype.limiting_points if phenotype else [],
        "病因判断": {
            1: "目前病因未定",
            2: "初步判断，尚待核实",
            3: "明确诊断或高置信度工作诊断",
        }[decision_core.final_stage],
        "会诊结论": [
            c.model_dump(
                include={
                    "diagnosis",
                    "priority",
                    "support_strength",
                    "rationale",
                    "limiting_points",
                }
            )
            for c in decision_core.conclusions
            if c.priority != "phenotype"
        ],
        "未解决的分歧": [
            c.summary for c in decision_core.unresolved_conflicts if c.is_core
        ],
    }
    with managed_specialist_model("reporter", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            output_type=NarrativeDraft,
            system_prompt=_PROMPT_PATH.read_text(encoding="utf-8"),
            retries=params.max_retries,
        )
        draft = run_agent_sync(
            agent,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            model_settings=params.model_settings(),
            usage_limits=UsageLimits(
                request_limit=resolve_effective_max_steps("reporter", params, None)
            ),
            on_progress=on_progress,
            label="reporter",
        ).output

    sections = [
        "# 间质性肺疾病多学科会诊纪要",
        f"**病例编号**：{decision_core.case_id}",
        lead + draft.assessment.strip(),
    ]
    workups = decision_core.recommended_workups
    if workups:
        actions = [f"- **{w.item}**　{w.purpose} {w.feasibility_note}" for w in workups]
        sections.append("## 后续安排\n\n" + "\n".join(actions))
    if decision_core.treatment_guidance:
        sections.append(
            "## 治疗与随访\n\n"
            + "\n\n".join(treatment_lines(decision_core.treatment_guidance))
        )
    sections.append(
        "## 各科意见\n\n"
        + "\n\n".join(f"**{name}**　{op}" for name, op in opinions.items())
    )
    return "\n\n".join(sections)


_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\s]+')


def _sanitize_filename_part(value: str) -> str:
    """清理文件名不安全字符与空白，防止路径分隔符污染。"""
    return _UNSAFE_FILENAME_RE.sub("_", value.strip()).strip("_")


def format_run_stem(trace: MDDTrace) -> str:
    """生成「病例编号_时间_模式_run_id」运行目录与 HTML 文件前缀。"""
    case_label = _sanitize_filename_part(trace.case_id) or "case"
    safe_mode = trace.ablation_mode.replace("+", "_")
    return f"{case_label}_{trace.timestamp}_{safe_mode}_{trace.run_id}"


def save_mdd_outputs(
    trace: MDDTrace,
    output_root: Path | None = None,
) -> Path:
    """将双层决策结果、全链路留痕与离线 HTML 报告按消融模式落盘至 outputs/mdd/<ablation_mode>/。"""
    root = output_root if output_root is not None else _DEFAULT_OUTPUT_ROOT
    stem = format_run_stem(trace)
    run_dir = root / trace.ablation_mode / stem
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    # 四份产物完整写入后才发布目录，配对续跑可直接识别已经完成的组。
    with TemporaryDirectory(dir=run_dir.parent) as tmp:
        stage = Path(tmp) / stem
        stage.mkdir()
        (stage / f"{stem}_decision.json").write_text(
            trace.decision.model_dump_json(indent=2),
            encoding="utf-8",
        )
        report = trace.decision.narrative_report_md
        (stage / f"{stem}.md").write_text(
            report + "\n",
            encoding="utf-8",
        )
        (stage / f"{stem}_trace.json").write_text(
            trace.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (stage / f"{stem}.html").write_text(
            render_mdd_html(trace),
            encoding="utf-8",
        )
        stage.rename(run_dir)
    return run_dir
