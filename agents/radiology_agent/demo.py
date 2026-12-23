"""面向临床医生的影像科 Agent 独立交互演示入口（含仅限本演示脚本的现场追问循环）。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

# 支持直接点击或 python agents/radiology_agent/demo.py 运行
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.models import Model

from agents.radiology_agent.agent import (
    CTDetail,
    CTFinding,
    CTRegion,
    probe_question,
    RadiologyDiseaseDomain,
    RadiologyRunResult,
    _RADIOLOGY_ALLOWED_DOMAINS,
    run_radiology_review,
)
from agents.radiology_agent.observations import observe
from agents.radiology_agent.reading_sheet import (
    build_scan_info,
    format_reading_for_prompt,
    format_reading_markdown,
)
from agents.specialist_runtime import (
    SpecialistRagDeps,
    execute_guideline_search,
    infer_population_group,
    managed_specialist_model,
    resolve_effective_max_steps,
)
from configs.ct_quant_config import load_ct_quant_config
from configs.ct_reader_config import load_ct_reader_config
from configs.llm_config import LLMParams, load_llm_config
from llm.client import run_agent_sync
from schemas.case_views import BaseAnchors, RadiologyView
from tools.ct_input import CTStudySession, DicomSeriesInfo, research_series, scan_unique_series, select_visual_series
from tools.ct_metadata import format_observations, format_scan_metadata, format_scan_metadata_for_agent
from tools.ct_quant import (
    CTQuantRecord,
    format_quant_for_prompt,
    format_quant_markdown,
    run_ct_quant,
    select_quant_series,
)
from tools.ct_reader.cache import CTObservationRecord
from tools.ct_reader.dicom import (
    CTSeriesInfo,
    StudyEntry,
    group_studies,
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

先核对本次目录和实际观察。所需图像在目录中时可按代号调阅。确认缺失时说明本次未提供，继续回答其余能核查的内容。标注不明、疑似和已提供未阅要分别说明。

工作原则：
1. 必须全程使用清晰、专业的临床中文回答医生的提问，不得在回答正文夹杂大段英文观察原文。
2. 严格基于已有 CT 观察记录、完整 HRCT 结构化阅片记录、三维定量测量清单、补充影像追问结果与权威 ILD 指南回答，禁止编造未观察到的征象或未检出的文献。
3. 涉及主肺动脉/升主动脉径线与 PA/Ao 比值、五肺叶容积与萎缩、肺气肿比例（%LAA-950）、各肺叶高密度负荷及胸段食管（上中段 vs 近膈肌段）口径时，直接依据三维定量测量清单作答，不得再调用 inspect_ct 去目测猜测尺寸。
4. 当医生询问上腹部脏器（如肝、胆）或 ≤5 mm 独立微小结节等超出本次胸腔定量视野与分辨率边界的问题时，如实向医生说明视野与分辨率边界，不硬猜、不强行调用 inspect_ct。
5. 仅当医生询问完整结构化阅片记录中标记为“未见报告”或“未明确”的征象、已有观察未覆盖的胸内形态疑点，或需要对已判读征象做进一步局部形态细节核实（单轮追问最多核查 5 次）时，才调用 inspect_ct；每次选择一个解剖区域及一个客观征象，由程序生成中性英文观察请求（必要时至多补问 1 次）。若结构化阅片记录已明确记为“有”或“明确无”且医生仅作咨询，或已因客观扫描条件记为“受限无法评估”，可直接依据既有记录及受限原因回答。
6. 当医生询问影像模式分级标准、指南门槛或定义依据时，调用 search_guidelines 查证。
7. 回答聚焦影像发现、定量边界、模式依据与进一步影像检查建议；使用自然流畅的临床中文表达，不要在回答正文里出现 `Q1`、`CT1`、`CT2` 等内部编号或系统开发术语。
"""

_SUGGEST_SYSTEM_PROMPT = """你正在为临床医生准备针对当前胸部 CT 影像 AI 的现场追问菜单。
请严格围绕“能通过复看当前 3D CT 胸部形态细节或结合权威影像指南回答”的问题，生成 3 到 4 个有增量价值的简短中文问题。
要求：
1. 全程使用简明中文，每题不超过 28 个字，不带序号。
2. 优先覆盖两类问题：
   - 初评尚未细查的客观胸部形态细节（如对侧/膈面胸膜病变、小气道征象、纵隔及腋窝淋巴结或某肺叶纤维化形态细节）；
   - 结合 ILD 指南的影像模式解释或假设推演（如为何本例不直接归为典型或很可能 UIP、若临床证实某种暴露或自身抗体阳性时影像应如何重新解读）。
3. 严格禁止以下四类无效问题：
   - 不得重复初评已经明确回答、或已明确因扫描条件/分辨率限制（如 ≤5 mm 独立结节、上腹脏器）而无法确认的问题；
   - 不得询问定量清单 Q1 已明确测出的尺寸类问题（如主肺动脉增不增宽、肺叶萎缩或食管口径）；
   - 不得询问患者临床病史（如是否有粉尘/石棉接触史、症状或血清抗体结果等 CT 图像看不到的信息）；
   - 不得询问机房或技师操作层面的问题（如原始扫描数据是否保留、能否补做重建等）。
"""


class SuggestedFollowups(BaseModel):
    """面向医生展示的推荐中文追问列表。"""

    questions: list[str] = Field(min_length=3, max_length=4)


@dataclass
class DemoFollowupDeps(SpecialistRagDeps):
    """演示追问代理的依赖容器。"""

    ct_session: CTStudySession | CTReadSession | None = None
    ct_trace: list[CTObservationRecord] = field(default_factory=list)
    quant_record: CTQuantRecord | None = None
    max_ct_probes_per_turn: int = 5
    turn_ct_probe_count: int = 0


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
    return BaseAnchors(age=age, sex=sex)


def _select_study(images_dir: Path) -> StudyEntry:
    stacks = scan_unique_series(images_dir)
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


def _format_series_line(series: CTSeriesInfo | None) -> str:
    if series is None:
        return "无影像序列"
    number = f"序列 {series.parameters.number} | " if isinstance(series, DicomSeriesInfo) else ""
    thickness = f"{series.thickness} mm" if series.thickness else "未标注"
    kernel = series.kernel or "未标注"
    return (
        f"检查日期 {series.study_date} | {number}{series.label}（默认显示） | "
        f"层厚 {thickness} | {series.frames} 层 | 重建核 {kernel}"
    )


_ZH_NUMERALS = ("一", "二", "三", "四", "五", "六", "七", "八", "九")


def format_demo_markdown(
    result: RadiologyRunResult,
    *,
    qa_turns: list[tuple[str, str]],
    qc_image_relpaths: dict[str, str] | None = None,
) -> str:
    """将影像初评、定量清单与现场追问记录排版为医生易读的 Markdown 纪要。"""
    op = result.opinion
    quant_line = (
        "已完成 TotalSegmentator 3D 定量测量"
        if result.ct_quant is not None
        else "未运行定量测量"
    )
    lines: list[str] = [
        "# 影像科 ILD 辅助评估演示报告",
        "",
        f"- **病例标识**：`{op.case_id}`",
        f"- **检查日期**：{result.series.study_date if result.series else '未提供'}",
        format_scan_metadata(result.series, result.ct_trace, result.ct_quant),
        f"- **三维 CT 定量测量**：{quant_line}",
        f"- **三维 CT 视觉观察**：已完成 {len(result.ct_trace)} 次观察与核查（原始英文视觉留痕见同目录 `result.json`）",
        "",
    ]

    sections: list[tuple[str, list[str]]] = [
        ("影像核心结论摘要", [op.clinical_summary]),
    ]
    if result.ct_quant is not None:
        sections.append(
            (
                "三维 CT 定量测量清单",
                [format_quant_markdown(result.ct_quant, qc_image_relpaths=qc_image_relpaths)],
            )
        )

    finding_lines: list[str] = []
    if not op.objective_findings:
        finding_lines.append("- （无）")
    else:
        for idx, item in enumerate(op.objective_findings, start=1):
            finding_lines.append(f"{idx}. **{item.dimension}**：{item.finding}")
    sections.append(("影像客观发现", finding_lines))

    diff_lines: list[str] = []
    if not op.differential_diagnoses:
        diff_lines.append("- 当前证据不足以形成明确的影像形态学鉴别方向。")
    else:
        for idx, cand in enumerate(op.differential_diagnoses, start=1):
            strength = _SUPPORT_LABELS.get(cand.support_strength, cand.support_strength)
            diff_lines.append(f"### {idx}. {cand.diagnosis}（{strength}）")
            diff_lines.append(f"- **综合依据**：{cand.rationale}")
            if cand.against_or_limiting_points:
                diff_lines.append(f"- **限制或不支持点**：{'；'.join(cand.against_or_limiting_points)}")
            if cand.cross_specialty_dependencies:
                diff_lines.append(f"- **需他科验证条件**：{'；'.join(cand.cross_specialty_dependencies)}")
            diff_lines.append("")
    sections.append(("影像形态学模式及鉴别方向", diff_lines))

    gap_lines: list[str] = []
    if not op.evidence_gaps:
        gap_lines.append("- 无额外影像检查缺口。")
    else:
        for gap in op.evidence_gaps:
            status = "已开待回报" if gap.is_pending else "待补/受限"
            gap_lines.append(f"- **[{status}] {gap.item}**：{gap.reason_needed}")
    sections.append(("影像科待补检查与技术局限", gap_lines))

    query_lines: list[str] = []
    if not op.cross_specialty_queries:
        query_lines.append("- 暂无。")
    else:
        for q in op.cross_specialty_queries:
            query_lines.append(f"- **向 {q.target_specialty} 核查**：{q.question}（线索：{q.clinical_context}）")
    sections.append(("建议临床专科核查的问题", query_lines))

    guide_lines: list[str] = []
    if not op.cited_guidelines:
        guide_lines.append("- 本次未引用特定指南片段。")
    else:
        for cite in op.cited_guidelines:
            guide_lines.append(f"- 《{cite.document_name}》：{cite.key_point}")
    sections.append(("参考指南依据", guide_lines))

    if qa_turns:
        qa_lines: list[str] = [""]
        for idx, (question, answer) in enumerate(qa_turns, start=1):
            qa_lines.append(f"### 追问 {idx}：{question}")
            qa_lines.append(answer)
            qa_lines.append("")
        sections.append(("医生现场追问记录", qa_lines))

    for sec_idx, (title, body_lines) in enumerate(sections):
        num = _ZH_NUMERALS[sec_idx] if sec_idx < len(_ZH_NUMERALS) else str(sec_idx + 1)
        lines.append(f"## {num}、{title}")
        lines.extend(body_lines)
        lines.append("")

    if result.reading_record is not None:
        lines.extend(
            [
                "<details>",
                "<summary>附录：影像科完整 HRCT 结构化阅片表单（点击展开）</summary>",
                "",
                format_reading_markdown(result.reading_record),
                "</details>",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def _build_followup_agent(model: Model, *, retries: int) -> Agent[DemoFollowupDeps, str]:
    agent = Agent(
        model=model,
        deps_type=DemoFollowupDeps,
        output_type=str,
        system_prompt=_FOLLOWUP_SYSTEM_PROMPT,
        retries=retries,
    )

    @agent.tool(sequential=True)
    def inspect_ct(
        ctx: RunContext[DemoFollowupDeps], region: CTRegion, finding: CTFinding,
        contrast_finding: CTFinding | None = None, detail: CTDetail | None = None,
        series_ref: str | None = None,
    ) -> str:
        """选择本次目录中的序列、区域及客观征象。省略序列时查看主序列。"""
        clean_question = probe_question(region, finding, contrast_finding, detail)
        if ctx.deps.turn_ct_probe_count >= ctx.deps.max_ct_probes_per_turn:
            raise ModelRetry(
                f"已达到本轮现场追问三维复核上限（{ctx.deps.max_ct_probes_per_turn} 次），"
                "请结合已有 Q1 定量清单与 CT 观察直接回复医生；超出视野或分辨率限制之处如实说明。"
            )
        assert ctx.deps.ct_session is not None
        print("  [复核 3D CT] 正在复核三维影像细节……", flush=True)
        record = observe(ctx.deps.ct_session, ctx.deps.ct_trace, clean_question, series_ref=series_ref)
        ctx.deps.turn_ct_probe_count += 1
        if all(existing.obs_id != record.obs_id for existing in ctx.deps.ct_trace):
            ctx.deps.ct_trace.append(record)
        return format_observations([record])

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
        retries=params.max_retries,
    )
    quant_block = (
        format_quant_for_prompt(result.ct_quant)
        if result.ct_quant is not None
        else "无定量清单"
    )
    reading_block = (
        format_reading_for_prompt(result.reading_record)
        if result.reading_record is not None
        else "无完整结构化阅片记录"
    )
    prompt = (
        f"序列参数：\n{format_scan_metadata_for_agent(result.series, result.ct_quant, result.ct_trace)}\n\n"
        f"三维 CT 定量测量清单（已测出项请勿再作为疑点推荐）：\n{quant_block}\n\n"
        f"影像科完整结构化阅片记录（已明确有/无项勿重复空泛追问，可聚焦未提及或待细化征象）：\n{reading_block}\n\n"
        f"影像科初评结构化结论：\n{result.opinion.model_dump_json(indent=2)}\n\n"
        "请生成 3 到 4 个适合医生现场向影像 AI 追问的中文问题。"
    )
    response = run_agent_sync(
        suggest_agent,
        prompt,
        model_settings=params.model_settings(),
        usage_limits=UsageLimits(request_limit=2),
        label="radiology:demo_suggest",
    )
    return [q.strip() for q in response.output.questions if q.strip()]


def _format_progress_zh(message: str) -> str:
    if message.startswith("指南检索："):
        return "正在检索 ILD 影像指南依据……"
    return message


def _ensure_demo_qc_images(
    output_dir: Path,
    quant_record: CTQuantRecord | None,
) -> dict[str, str]:
    if quant_record is None:
        return {}
    relpaths: dict[str, str] = {}
    for key, src_str, filename in (
        ("vessels", quant_record.qc_images.vessels_png, "qc_vessels.png"),
        ("esophagus", quant_record.qc_images.esophagus_png, "qc_esophagus.png"),
        ("lobes", quant_record.qc_images.lobes_png, "qc_lobes.png"),
    ):
        if not src_str:
            continue
        src = Path(src_str)
        if not src.is_file():
            continue
        dst = output_dir / filename
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        relpaths[key] = filename
    return relpaths


def _save_demo_artifacts(
    output_dir: Path,
    result: RadiologyRunResult,
    *,
    qa_turns: list[tuple[str, str]],
    retrieval_trace: list[RetrievalResult],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.md"
    json_path = output_dir / "result.json"
    qc_relpaths = _ensure_demo_qc_images(output_dir, result.ct_quant)

    report_path.write_text(
        format_demo_markdown(
            result,
            qa_turns=qa_turns,
            qc_image_relpaths=qc_relpaths,
        ),
        encoding="utf-8",
    )
    payload = {
        "initial_review": result.opinion.model_dump(),
        "reading_record": (
            result.reading_record.model_dump()
            if result.reading_record is not None
            else None
        ),
        "series": research_series(result.series).model_dump() if result.series is not None else None,
        "ct_quant": result.ct_quant.model_dump() if result.ct_quant is not None else None,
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
    parser.add_argument("--quant-config", type=Path, default=None, help="Path to ct_quant.yaml config.")
    args = parser.parse_args()

    print("=== ILD-MDD 影像科智能体独立临床演示 ===")
    study = _select_study(args.images_dir)
    selected_stack = select_visual_series(study.series)
    selected_quant_stack = select_quant_series(study.series)
    if selected_stack.paths == selected_quant_stack.paths:
        print(f"\n视觉推荐序列（与定量相同）：{_format_series_line(selected_stack.info)}")
    else:
        print(f"\n视觉推荐序列：{_format_series_line(selected_stack.info)}")
        print(f"已自动优选定量序列：{_format_series_line(selected_quant_stack.info)}")

    anchors = _prompt_optional_anchors()
    identifiers = (study.patient_name, study.patient_key[0], study.study_uid, str(args.images_dir.resolve()))

    def contains_identity(text: str) -> bool:
        compact = "".join(text.split()).casefold()
        return any("".join(value.split()).casefold() in compact for value in identifiers if value.strip())

    if contains_identity(f"{anchors.age or ''} {anchors.sex or ''}"):
        raise ValueError("人口学信息中检测到影像登记标识，请核对输入")
    case_id = "ILD-" + sha256(study.study_uid.encode()).hexdigest()[:12]
    view = RadiologyView(base_anchors=anchors, hrct_dicom_path=str(args.images_dir))

    llm_cfg = load_llm_config("radiology", config_path=args.config)
    ct_cfg = load_ct_reader_config(config_path=args.ct_config)
    quant_cfg = load_ct_quant_config(config_path=args.quant_config)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = args.output_dir / f"{stamp}_{case_id}"

    with managed_specialist_model("radiology", None, llm_cfg) as (resolved_model, params):
        effective_max_steps = resolve_effective_max_steps("radiology", params, None)

        print("\n开始运行影像科独立评估……", flush=True)
        print("  [进展] 正在进行 3D CT 定量分割与几何测量（Q1）……", flush=True)
        quant_record = run_ct_quant(
            series_stack=selected_quant_stack,
            config=quant_cfg,
            use_cache=True,
            qc_output_dir=run_dir,
        )

        print(f"  [Q1] {'已复用缓存' if quant_record.cached else '已重新计算'}", flush=True)

        with (
            CTStudySession(
                study.series,
                config=ct_cfg,
                use_cache=True,
            ) as ct_session,
            RagFlowRetriever() as retriever,
        ):
            result = run_radiology_review(
                case_id,
                view,
                model=resolved_model,
                config=params,
                retriever=retriever,
                ct_session=ct_session,
                quant_record=quant_record,
                max_steps=effective_max_steps,
                on_progress=lambda msg: print(f"  [进展] {_format_progress_zh(msg)}", flush=True),
            )

            print(f"  [CT1] {'已复用缓存' if result.ct_trace[0].cached else '已重新阅片'}", flush=True)
            if len(result.ct_trace) > 1:
                probes = result.ct_trace[1:]
                cached_probes = sum(1 for rec in probes if rec.cached)
                print(
                    f"  [CT2-CT{len(result.ct_trace)}] Pass 1 定向观察 {len(probes)} 项（复用缓存 {cached_probes} 项）",
                    flush=True,
                )

            qa_turns: list[tuple[str, str]] = []
            all_retrieval_trace = list(result.retrieval_trace)
            qc_relpaths = _ensure_demo_qc_images(run_dir, result.ct_quant)
            report_text = format_demo_markdown(
                result,
                qa_turns=qa_turns,
                qc_image_relpaths=qc_relpaths,
            )
            print("\n" + "=" * 72)
            print(report_text)
            print("=" * 72)

            report_path = _save_demo_artifacts(
                run_dir,
                result,
                qa_turns=qa_turns,
                retrieval_trace=all_retrieval_trace,
            )
            print(f"\n评估结果已保存至：{report_path}")
            for key, label in (
                ("vessels", "大血管测量质控图"),
                ("esophagus", "胸段食管测量质控图"),
                ("lobes", "五肺叶分割质控图"),
            ):
                if key in qc_relpaths:
                    print(f"  {label}：{(run_dir / qc_relpaths[key])}")

            print("\n正在整理本例推荐追问……", flush=True)
            suggestions = _generate_suggested_followups(resolved_model, params, result)
            print("\n推荐追问（输入编号快速提问，或直接输入任意中文问题；输入 /退出 结束）：")
            for idx, q_text in enumerate(suggestions, start=1):
                print(f"  {idx}. {q_text}")

            followup_agent = _build_followup_agent(resolved_model, retries=params.max_retries)
            deps = DemoFollowupDeps(
                retriever=retriever,
                population_group=infer_population_group(anchors.age),
                ct_session=ct_session,
                ct_trace=list(result.ct_trace),
                quant_record=result.ct_quant,
                max_ct_probes_per_turn=5,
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

                if contains_identity(question):
                    print("问题包含影像登记标识，请去除后重新提问。")
                    continue
                obs_block = format_observations(deps.ct_trace)
                quant_block = (
                    format_quant_for_prompt(deps.quant_record)
                    if deps.quant_record is not None
                    else "无"
                )
                history_block = (
                    "\n\n".join(
                        f"Q: {q}\nA: {a}" for q, a in qa_turns[-4:]
                    )
                    if qa_turns
                    else "无"
                )
                reading_block = (
                    format_reading_for_prompt(result.reading_record)
                    if result.reading_record is not None
                    else "无"
                )
                followup_prompt = (
                    f"患者基础信息：{anchors.model_dump_json()}\n"
                    f"序列参数：\n{format_scan_metadata_for_agent(result.series, result.ct_quant, result.ct_trace)}\n\n"
                    f"三维 CT 定量测量清单：\n{quant_block}\n\n"
                    f"影像科完整 HRCT 结构化阅片记录：\n{reading_block}\n\n"
                    f"影像科初评结构化结论：\n{result.opinion.model_dump_json(indent=2)}\n\n"
                    f"已有 CT 视觉观察记录：\n{obs_block}\n\n"
                    f"此前演示问答：\n{history_block}\n\n"
                    f"医生最新提问：{question}"
                )
                deps.turn_ct_probe_count = 0
                trace_start = len(deps.retrieval_trace)
                response = run_agent_sync(
                    followup_agent,
                    followup_prompt,
                    deps=deps,
                    model_settings=params.model_settings(),
                    usage_limits=UsageLimits(request_limit=effective_max_steps),
                    on_progress=print,
                    label="radiology:demo_followup",
                )
                answer = response.output.strip()
                qa_turns.append((question, answer))
                all_retrieval_trace.extend(deps.retrieval_trace[trace_start:])
                reading = result.reading_record
                if reading is not None:
                    reading = reading.model_copy(update={
                        "scan_info": build_scan_info(case_id, view, result.series, deps.ct_trace),
                    })
                result = result.model_copy(
                    update={
                        "reading_record": reading,
                        "ct_trace": list(deps.ct_trace),
                        "retrieval_trace": list(all_retrieval_trace),
                    }
                )
                _save_demo_artifacts(
                    run_dir,
                    result,
                    qa_turns=qa_turns,
                    retrieval_trace=all_retrieval_trace,
                )
                print(f"\n影像科助手 >\n{answer}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n演示已中断。")
