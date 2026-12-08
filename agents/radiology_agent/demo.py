"""面向临床医生的影像科 Agent 独立交互演示入口（含仅限本演示脚本的现场追问循环）。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import sys

# 支持直接点击或 python agents/radiology_agent/demo.py 运行
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.radiology_agent.agent import (
    RadiologyDiseaseDomain,
    RadiologyRunResult,
    _RADIOLOGY_ALLOWED_DOMAINS,
    run_radiology_review,
)
from agents.specialist_runtime import (
    SpecialistRagDeps,
    execute_guideline_search,
    infer_population_group,
    resolve_effective_max_steps,
    resolve_specialist_model,
)
from configs.ct_reader_config import load_ct_reader_config
from configs.llm_config import LLMParams, load_llm_config
from schemas.case_views import BaseAnchors, RadiologyView
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import (
    CTSeriesInfo,
    StudyEntry,
    group_studies,
    scan_series,
    select_best_series,
)
from tools.ct_reader.session import CTReadSession
from tools.ragflow.retrieve import (
    DiagnosticClinicalStage,
    RagFlowRetriever,
    RetrievalResult,
    SpecialScenario,
)

_DEFAULT_IMAGES_DIR = _REPO_ROOT / "data" / "images"
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "radiology_demo"
_SUPPORT_LABELS = {
    "strong": "强支持",
    "moderate": "中等支持",
    "weak": "弱支持",
}
_FOLLOWUP_SYSTEM_PROMPT = """你正在协助临床医生现场审阅并讨论一名患者的胸部 CT 影像评估结果。

工作原则：
1. 必须全程使用清晰、专业的临床中文回答医生的提问，不得在回答正文夹杂大段英文观察原文。
2. 严格基于已有 CT 观察记录、补充影像追问结果与权威 ILD 指南回答，禁止编造未观察到的征象或未检出的文献。
3. 当医生询问具体影像细节、征象分布、伴随结构改变或已有观察未覆盖的部位时，主动调用 inspect_ct，用简短、聚焦且不带病名诱导的英文客观问句向 3D CT 视觉工具核查，再结合返回的新观察编号用中文向医生解释结果。
4. 当医生询问影像模式分级标准、指南门槛或定义依据时，调用 search_guidelines 查证。
5. 若因非增强扫描、缺呼气相或层厚分辨率限制无法确认细微征象，如实向医生说明限制条件。
6. 回答聚焦影像发现、模式依据与进一步影像检查建议，不使用系统内部开发术语。
"""

_SUGGEST_SYSTEM_PROMPT = """你正在为临床医生准备针对当前胸部 CT 影像 AI 的现场追问菜单。
请严格围绕“能通过复看当前 3D CT 或结合权威影像指南回答”的问题，生成 3 到 4 个有增量价值的简短中文问题。
要求：
1. 全程使用简明中文，每题不超过 28 个字，不带序号。
2. 优先覆盖两类问题：
   - 初评尚未细查的其他客观 CT 细节（如对侧/膈面胸膜病变、肺气肿亚型与范围、食管/纵隔及腋窝淋巴结或主肺动脉细节）；
   - 结合 ILD 指南的影像模式解释或假设推演（如为何本例不直接归为典型或很可能 UIP、若临床证实某种暴露或自身抗体阳性时影像应如何重新解读）。
3. 严格禁止以下三类无效问题：
   - 不得重复初评已经追问过、或已明确因扫描条件/分辨率限制而无法确认的问题；
   - 不得询问患者临床病史（如是否有粉尘/石棉接触史、症状或血清抗体结果等 CT 图像看不到的信息）；
   - 不得询问机房或技师操作层面的问题（如原始扫描数据是否保留、能否补做重建等）。
"""


class SuggestedFollowups(BaseModel):
    """面向医生展示的推荐中文追问列表。"""

    questions: list[str] = Field(min_length=3, max_length=4)


@dataclass
class DemoFollowupDeps(SpecialistRagDeps):
    """演示追问代理的依赖容器。"""

    ct_session: CTReadSession | None = None
    ct_trace: list[CTObservationRecord] = field(default_factory=list)


def _choose_index(prompt: str, count: int) -> int:
    while True:
        choice = input(prompt).strip()
        if choice.isdecimal() and 1 <= int(choice) <= count:
            return int(choice) - 1
        print(f"请输入 1 到 {count} 之间的数字编号。")


def _prompt_optional_anchors() -> BaseAnchors:
    print("\n可选填写基础人口学信息（直接回车可跳过）：")
    age = input("年龄（如 65岁）> ").strip() or None
    sex = input("性别（如 男/女）> ").strip() or None
    bmi = input("BMI（如 24.5）> ").strip() or None
    return BaseAnchors(age=age, sex=sex, bmi=bmi)


def _select_study(images_dir: Path) -> StudyEntry:
    stacks = scan_series(images_dir)
    studies = group_studies(stacks)
    if not studies:
        raise ValueError(f"未在 {images_dir} 中找到可用的 3D CT 序列。")

    by_patient: dict[str, list[StudyEntry]] = {}
    for entry in studies:
        by_patient.setdefault(entry.patient_name, []).append(entry)

    patients = list(by_patient.items())
    print(f"\n在 {images_dir} 中共发现 {len(patients)} 位患者的胸部 CT：")
    for idx, (name, patient_studies) in enumerate(patients, start=1):
        print(f"  {idx}. {name} · {len(patient_studies)} 次检查")

    if len(patients) == 1:
        _, patient_studies = patients[0]
        print(f"自动选中唯一患者：{patients[0][0]}")
    else:
        chosen = _choose_index("\n请选择患者编号 > ", len(patients))
        _, patient_studies = patients[chosen]

    if len(patient_studies) == 1:
        return patient_studies[0]

    print("\n请选择检查日期：")
    for idx, entry in enumerate(patient_studies, start=1):
        print(f"  {idx}. {entry.study_date} · {len(entry.series)} 套 CT 序列")
    return patient_studies[_choose_index("\n请选择检查编号 > ", len(patient_studies))]


def _sanitize_case_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned or "radiology_case"


def _format_series_line(series: CTSeriesInfo | None) -> str:
    if series is None:
        return "无影像序列"
    thickness = f"{series.thickness} mm" if series.thickness else "未标注"
    kernel = series.kernel or "未标注"
    return (
        f"检查日期 {series.study_date} | {series.label} | "
        f"层厚 {thickness} | {series.frames} 层 | 重建核 {kernel}"
    )


def format_demo_markdown(
    result: RadiologyRunResult,
    *,
    patient_label: str,
    qa_turns: list[tuple[str, str]],
) -> str:
    """将影像初评与现场追问记录排版为医生易读的 Markdown 纪要。"""
    op = result.opinion
    lines: list[str] = [
        f"# 影像科 ILD 辅助评估演示报告（{patient_label}）",
        "",
        f"- **病例标识**：`{op.case_id}`",
        f"- **选用序列**：{_format_series_line(result.series)}",
        f"- **三维 CT 视觉观察**：已完成 {len(result.ct_trace)} 次观察与核查（原始英文视觉留痕见同目录 `result.json`）",
        "",
        "## 一、影像核心结论摘要",
        op.clinical_summary,
        "",
        "## 二、分维度影像推理链",
    ]

    if not op.reasoning_chain:
        lines.append("- （无）")
    else:
        for idx, item in enumerate(op.reasoning_chain, start=1):
            refs: list[str] = []
            if item.supporting_fact_ids:
                refs.append("观察依据: " + ", ".join(item.supporting_fact_ids))
            if item.cited_chunk_ids:
                refs.append("指南片段: " + ", ".join(item.cited_chunk_ids))
            suffix = f"（{'；'.join(refs)}）" if refs else ""
            lines.append(f"{idx}. **{item.dimension}**：{item.finding}{suffix}")

    lines.extend(["", "## 三、影像形态学模式及鉴别方向"])
    if not op.differential_diagnoses:
        lines.append("- 当前证据不足以形成明确的影像形态学鉴别方向。")
    else:
        for idx, cand in enumerate(op.differential_diagnoses, start=1):
            strength = _SUPPORT_LABELS.get(cand.support_strength, cand.support_strength)
            lines.append(f"### {idx}. {cand.diagnosis}（{strength}）")
            lines.append(f"- **综合依据**：{cand.rationale}")
            if cand.supporting_fact_ids:
                lines.append(f"- **对应 CT 观察**：{', '.join(cand.supporting_fact_ids)}")
            if cand.against_or_limiting_points:
                lines.append(f"- **限制或不支持点**：{'；'.join(cand.against_or_limiting_points)}")
            if cand.cross_specialty_dependencies:
                lines.append(f"- **需他科验证条件**：{'；'.join(cand.cross_specialty_dependencies)}")
            lines.append("")

    lines.extend(["## 四、影像科待补检查与技术局限"])
    if not op.evidence_gaps:
        lines.append("- 无额外影像检查缺口。")
    else:
        for gap in op.evidence_gaps:
            status = "已开待回报" if gap.is_pending else "待补/受限"
            lines.append(f"- **[{status}] {gap.item}**：{gap.reason_needed}")

    lines.extend(["", "## 五、建议临床专科核查的问题"])
    if not op.cross_specialty_queries:
        lines.append("- 暂无。")
    else:
        for q in op.cross_specialty_queries:
            lines.append(f"- **向 {q.target_specialty} 核查**：{q.question}（线索：{q.clinical_context}）")

    lines.extend(["", "## 六、参考指南依据"])
    if not op.cited_guidelines:
        lines.append("- 本次未引用特定指南片段。")
    else:
        for cite in op.cited_guidelines:
            lines.append(f"- `{cite.chunk_id}` 《{cite.document_name}》：{cite.key_point}")

    if qa_turns:
        lines.extend(["", "## 七、医生现场追问记录", ""])
        for idx, (question, answer) in enumerate(qa_turns, start=1):
            lines.append(f"### 追问 {idx}：{question}")
            lines.append(answer)
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def _build_followup_agent(model: Model) -> Agent[DemoFollowupDeps, str]:
    agent = Agent(
        model=model,
        deps_type=DemoFollowupDeps,
        output_type=str,
        system_prompt=_FOLLOWUP_SYSTEM_PROMPT,
    )

    @agent.tool
    def inspect_ct(ctx: RunContext[DemoFollowupDeps], question: str) -> str:
        """向当前 3D CT 视觉会话发起客观英文追问以核查影像细节。"""
        clean_question = question.strip()
        if not clean_question:
            raise ModelRetry("追问内容不能为空，请提供聚焦的英文客观影像征象问句。")
        assert ctx.deps.ct_session is not None
        print("  [复核 3D CT] 正在复核三维影像细节……", flush=True)
        record = ctx.deps.ct_session.ask(clean_question)
        ctx.deps.ct_trace.append(record)
        return f"[{record.obs_id}]\n{record.text}"

    @agent.tool
    def search_guidelines(
        ctx: RunContext[DemoFollowupDeps],
        query: str,
        disease_domains: list[RadiologyDiseaseDomain],
        special_scenarios: list[SpecialScenario] | None = None,
        clinical_stages: list[DiagnosticClinicalStage] | None = None,
    ) -> str:
        """按需检索 ILD 影像指南依据。"""
        print("  [检索指南] 正在查阅相关 ILD 指南依据……", flush=True)
        return execute_guideline_search(
            ctx.deps,
            query=query,
            disease_domains=disease_domains,
            allowed_domains=_RADIOLOGY_ALLOWED_DOMAINS,
            special_scenarios=special_scenarios,
            clinical_stages=clinical_stages,
            empty_domains_hint="disease_domains 不能为空，请至少指定 1 个疾病领域（通用规范传 ['通用ILD']）。",
        )

    return agent


def _generate_suggested_followups(
    model: Model,
    params: LLMParams,
    result: RadiologyRunResult,
) -> list[str]:
    """基于当前病例的影像评估结果生成 3-4 个中文推荐追问供医生点选。"""
    suggest_agent = Agent(
        model=model,
        output_type=SuggestedFollowups,
        system_prompt=_SUGGEST_SYSTEM_PROMPT,
    )
    initial_probes = [
        obs.prompt for obs in result.ct_trace if obs.kind == "probe"
    ]
    probes_block = (
        "\n".join(f"- {q}" for q in initial_probes)
        if initial_probes
        else "无"
    )
    prompt = (
        f"初评已经向 3D CT 追问并核查过的问题（请勿重复）：\n{probes_block}\n\n"
        f"影像科初评结构化结论：\n{result.opinion.model_dump_json(indent=2)}\n\n"
        "请生成 3 到 4 个适合医生现场向影像 AI 追问的中文问题。"
    )
    response = suggest_agent.run_sync(
        prompt,
        model_settings=params.model_settings(),
        usage_limits=UsageLimits(request_limit=2),
    )
    return [q.strip() for q in response.output.questions if q.strip()]


def _format_progress_zh(message: str) -> str:
    if message.startswith("影像追问："):
        return "正在复核三维 CT 影像细节……"
    if message.startswith("指南检索："):
        return "正在检索 ILD 影像指南依据……"
    return message


def _save_demo_artifacts(
    output_dir: Path,
    result: RadiologyRunResult,
    *,
    patient_label: str,
    qa_turns: list[tuple[str, str]],
    retrieval_trace: list[RetrievalResult],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.md"
    json_path = output_dir / "result.json"

    report_path.write_text(
        format_demo_markdown(result, patient_label=patient_label, qa_turns=qa_turns),
        encoding="utf-8",
    )
    payload = {
        "patient_label": patient_label,
        "initial_review": result.opinion.model_dump(),
        "series": result.series.model_dump() if result.series is not None else None,
        "ct_trace": [obs.model_dump() for obs in result.ct_trace],
        "retrieval_trace": [item.model_dump() for item in retrieval_trace],
        "followup_qa": [{"question": q, "answer": a} for q, a in qa_turns],
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive radiology agent demo for clinician review (with demo-only follow-up Q&A)."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=_DEFAULT_IMAGES_DIR,
        help="Root directory containing patient DICOM studies.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help="Directory to save demo markdown and JSON outputs.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to llm.yaml config.")
    parser.add_argument("--ct-config", type=Path, default=None, help="Path to ct_reader.yaml config.")
    parser.add_argument("--no-ct-cache", action="store_true", help="Disable ct_reader disk cache.")
    parser.add_argument("--max-ct-probes", type=int, default=3, help="Max CT probes during initial review.")
    args = parser.parse_args()

    print("=== ILD-MDD 影像科智能体独立临床演示 ===")
    study = _select_study(args.images_dir)
    selected_stack = select_best_series(study.series)
    print(f"\n已自动优选序列：{_format_series_line(selected_stack.info)}")

    anchors = _prompt_optional_anchors()
    case_id = _sanitize_case_id(study.patient_name)
    view = RadiologyView(base_anchors=anchors, hrct_dicom_path=str(args.images_dir))

    llm_cfg = load_llm_config("radiology", config_path=args.config)
    ct_cfg = load_ct_reader_config(config_path=args.ct_config)
    resolved_model, params = resolve_specialist_model("radiology", None, llm_cfg)
    effective_max_steps = resolve_effective_max_steps("radiology", params, None)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_dir / f"{stamp}_{case_id}"

    with (
        CTReadSession(
            series_stack=selected_stack,
            config=ct_cfg,
            use_cache=not args.no_ct_cache,
        ) as ct_session,
        RagFlowRetriever() as retriever,
    ):
        print("\n开始运行影像科独立评估……", flush=True)
        result = run_radiology_review(
            case_id,
            view,
            model=resolved_model,
            config=params,
            retriever=retriever,
            ct_session=ct_session,
            max_steps=effective_max_steps,
            max_ct_probes=args.max_ct_probes,
            on_progress=lambda msg: print(f"  [进展] {_format_progress_zh(msg)}", flush=True),
        )

        qa_turns: list[tuple[str, str]] = []
        all_retrieval_trace = list(result.retrieval_trace)
        report_text = format_demo_markdown(
            result,
            patient_label=study.patient_name,
            qa_turns=qa_turns,
        )
        print("\n" + "=" * 72)
        print(report_text)
        print("=" * 72)

        report_path = _save_demo_artifacts(
            run_dir,
            result,
            patient_label=study.patient_name,
            qa_turns=qa_turns,
            retrieval_trace=all_retrieval_trace,
        )
        print(f"\n评估结果已保存至：{report_path}")

        print("\n正在整理本例推荐追问……", flush=True)
        suggestions = _generate_suggested_followups(resolved_model, params, result)
        print("\n推荐追问（输入编号快速提问，或直接输入任意中文问题；输入 /退出 结束）：")
        for idx, q_text in enumerate(suggestions, start=1):
            print(f"  {idx}. {q_text}")

        followup_agent = _build_followup_agent(resolved_model)
        deps = DemoFollowupDeps(
            retriever=retriever,
            population_group=infer_population_group(anchors.age),
            ct_session=ct_session,
            ct_trace=list(result.ct_trace),
        )

        while True:
            try:
                raw_input = input("\n医生追问（编号或中文问题）> ").strip()
            except EOFError:
                print("\n演示结束。")
                break
            if not raw_input:
                continue
            if raw_input in {"/退出", "/quit", "/exit"}:
                print("演示结束。")
                break

            if raw_input.isdecimal() and 1 <= int(raw_input) <= len(suggestions):
                question = suggestions[int(raw_input) - 1]
                print(f"已选追问：{question}", flush=True)
            else:
                question = raw_input

            obs_block = "\n\n".join(
                f"[{obs.obs_id}]\n{obs.text}" for obs in deps.ct_trace
            )
            history_block = (
                "\n\n".join(
                    f"Q: {q}\nA: {a}" for q, a in qa_turns[-4:]
                )
                if qa_turns
                else "无"
            )
            followup_prompt = (
                f"患者基础信息：{anchors.model_dump_json()}\n"
                f"序列参数：{_format_series_line(result.series)}\n\n"
                f"影像科初评结构化结论：\n{result.opinion.model_dump_json(indent=2)}\n\n"
                f"已有 CT 视觉观察记录：\n{obs_block}\n\n"
                f"此前演示问答：\n{history_block}\n\n"
                f"医生最新提问：{question}"
            )
            trace_start = len(deps.retrieval_trace)
            response = followup_agent.run_sync(
                followup_prompt,
                deps=deps,
                model_settings=params.model_settings(),
                usage_limits=UsageLimits(request_limit=effective_max_steps),
            )
            answer = response.output.strip()
            qa_turns.append((question, answer))
            all_retrieval_trace.extend(deps.retrieval_trace[trace_start:])
            result = result.model_copy(
                update={
                    "ct_trace": list(deps.ct_trace),
                    "retrieval_trace": list(all_retrieval_trace),
                }
            )
            _save_demo_artifacts(
                run_dir,
                result,
                patient_label=study.patient_name,
                qa_turns=qa_turns,
                retrieval_trace=all_retrieval_trace,
            )
            print(f"\n影像科助手 >\n{answer}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n演示已中断。")
