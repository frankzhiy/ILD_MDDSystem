"""临床会诊纪要与会诊产物落盘。"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.models import Model

from agents.specialist_runtime import (
    managed_specialist_model,
    resolve_effective_max_steps,
    validate_patient_description,
)
from configs.llm_config import LLMConfig, LLMParams
from llm.client import ProgressCallback, run_agent_sync
from mdd_orchestrator.html_renderer import qc_image_uris, render_clinical_html, render_mdd_html
from mdd_orchestrator.treatment import treatment_lines
from schemas.case_views import BaseAnchors, ClinicalFact
from schemas.mdd_decision import MDDDecision, MDDTrace
from tools.ct_quant.schema import CTQuantQCImages
from schemas.mdd_state import workup_name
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
        description="用一句约40字的病历用语写出已确认的肺部病变和影像模式。有首选病因时按现有把握表述，只有待鉴别方向时保留未定。依据仅选最有鉴别力的阳性所见，阴性结果由对应专科单列。",
    )


class DisputedNarrative(NarrativeDraft):
    key_limitation: str | None = Field(
        default=None,
        description="仅补充一处会改变判断的实际发现和它提示的另一种可能，一句约30字。保留尚待确认的程度。无此发现时留空。检查安排由其他栏目呈现。",
    )


def _check_lab_interpretations(
    measurements: Sequence[ClinicalFact], sources: Sequence[str], text: str,
) -> None:
    """核对原记录中的项目名、缩写及原读数附近的直接判读。这里不设临床阈值。"""
    def compact(value: str) -> str:
        return re.sub(r"\s+", "", value).casefold()

    report = compact(text)
    evidence = "。".join(compact(v) for v in sources)
    for fact in measurements:
        label, sep, reading = fact.content.partition("：")
        if not sep or not reading:
            continue
        aliases = [part for part in (label, *re.split(r"[()（）]", label)) if part]
        if not aliases:
            continue
        names = "|".join(re.escape(compact(a)) for a in aliases)
        raw = re.escape(compact(reading))
        pattern = re.compile(
            rf"(?<![a-z0-9])(?:{names})[：:]?(?:{raw})?(?:轻度|明显|略|显著)?"
            r"(升高|增高|偏高|降低|偏低|阴性|阳性|临界|正常)"
        )
        unsupported = set(pattern.findall(report)).difference(pattern.findall(evidence))
        if unsupported:
            raise ModelRetry(
                f"给出的记录和会诊依据未明确支持对{label}的“{'、'.join(sorted(unsupported))}”判读。"
                "请省略该项或仅照录原数值和单位，保留会诊原有判断。"
            )


def generate_narrative_report(
    decision_core: MDDDecision,
    *,
    latest_opinions: dict[Specialty, SpecialistOpinion],
    source_facts: dict[str, str] | None = None,
    base_anchors: BaseAnchors | None = None,
    clinical_facts: Sequence[ClinicalFact] = (),
    model: Model | None = None,
    config: LLMConfig | LLMParams | None = None,
    on_progress: ProgressCallback | None = None,
) -> str:
    """只撰写会诊综合判断。署名意见、检查项目及治疗沿用原文。"""
    opinions = {
        _SPECIALTY_LABELS[k]: op.clinical_summary for k, op in latest_opinions.items()
    }
    phenotype = next(
        (c for c in decision_core.conclusions if c.priority == "phenotype"), None
    )
    primary = [c for c in decision_core.conclusions if c.priority == "primary"]
    directions = primary or [c for c in decision_core.conclusions if c.priority == "secondary"]
    records = source_facts or {}
    disputes = [c.topic for c in decision_core.unresolved_conflicts if c.is_core]
    payload = {
        "已确认的肺部病变": phenotype.diagnosis if phenotype else None,
        "混合模式组成": decision_core.pattern_components if decision_core.working_pattern == "混合型" else [],
        "影像模式": decision_core.working_pattern,
        "病变依据": phenotype.rationale if phenotype and not primary else None,
        "病因判断": {
            1: "目前病因未定",
            2: "倾向该病因，尚未确诊" if primary else "尚无首选病因，仅列待鉴别方向",
            3: "明确诊断或高置信度工作诊断",
        }[decision_core.final_stage],
        "会诊结论": [
            {
                "首选诊断" if primary else "待鉴别的病因": c.diagnosis,
                "依据": c.rationale,
                "相关病历原文": [records[fid] for fid in c.supporting_fact_ids if fid in records],
            }
            for c in directions
        ],
        "未解决的分歧": disputes,
    }
    cited = {fid for c in directions for fid in c.supporting_fact_ids if fid in records}
    measurements = {
        f.fact_id: f for f in clinical_facts
        if f.fact_id in cited and f.content == records[f.fact_id] and f.source_field.startswith("lab.")
        and f.polarity == "neutral" and f.measurement is not None and f.measurement.value is not None
    }
    sources = [records[fid] for fid in cited] + [c.rationale for c in directions]
    if base_anchors and (anchors := base_anchors.model_dump(exclude_none=True)):
        payload["基本资料"] = anchors
    with managed_specialist_model("reporter", model, config) as (resolved, params):
        agent = Agent(
            model=resolved,
            output_type=DisputedNarrative if disputes else NarrativeDraft,
            system_prompt=_PROMPT_PATH.read_text(encoding="utf-8"),
            retries=params.max_retries,
        )
        @agent.output_validator
        def _check_assessment(draft: NarrativeDraft) -> NarrativeDraft:
            limitation = draft.key_limitation if isinstance(draft, DisputedNarrative) else None
            validate_patient_description(
                base_anchors.sex if base_anchors else None, draft.assessment, limitation or "",
            )
            _check_lab_interpretations(
                list(measurements.values()), sources, draft.assessment + "。" + (limitation or ""),
            )
            return draft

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

    assessment = draft.assessment.strip()
    if isinstance(draft, DisputedNarrative) and draft.key_limitation:
        assessment += draft.key_limitation.strip()
    sections = [
        "# 间质性肺疾病多学科会诊纪要",
        f"**病例编号**：{decision_core.case_id}",
        assessment,
    ]
    sections.append(
        "## 各科意见\n\n"
        + "\n\n".join(f"**{name}**　{op}" for name, op in opinions.items())
    )
    if decision_core.recommended_workups:
        groups: dict[str, list[str]] = {}
        for workup in sorted(decision_core.recommended_workups, key=lambda w: not w.urgent):
            if workup.urgent:
                label = "优先处理"
            elif workup.category == "safety_baseline":
                label = "处置与用药安全"
            elif workup.category == "auxiliary_followup":
                label = "复评与随访"
            else:
                label = {"essential": "病因核查", "targeted": "定向复核", "optional": "酌情检查"}[workup.priority]
            text = workup.item
            if workup.feasibility_note:
                text += f"（{workup.feasibility_note}）"
            groups.setdefault(label, []).append(text)
        actions = [
            f"**{label}**　{items[0]}" if len(items) == 1
            else f"**{label}**\n\n" + "\n".join(f"- {item}" for item in items)
            for label, items in groups.items()
        ]
        sections.append("## 后续安排\n\n" + "\n\n".join(actions))
    covered = {w.item for w in decision_core.recommended_workups}
    safety = decision_core.treatment_guidance.pre_treatment_safety if decision_core.treatment_guidance else ""
    remaining = [
        gap.item for gap in decision_core.pending_gaps
        if workup_name(gap.item, is_pending=True) not in covered
        and workup_name(gap.item, is_pending=True) not in safety
    ]
    if remaining:
        sections.append("## 待回报项目\n\n" + "\n".join(f"- {item}" for item in remaining))
    if decision_core.treatment_guidance:
        sections.append(
            "## 治疗与随访\n\n"
            + "\n\n".join(treatment_lines(decision_core.treatment_guidance))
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


def _published_images(trace: MDDTrace, directory: Path, research: str) -> dict[str, str]:
    """新报告按 Trace 校验内嵌图。旧报告仅从同一任务的定量缓存重建。"""
    if trace.qc_uri_sha256:
        found = {
            sha256(uri.encode("ascii")).hexdigest(): uri
            for uri in re.findall(r'<img src="(data:image/png;base64,[A-Za-z0-9+/]+=*)"', research)
        }
        if not trace.ct_quant or not set(trace.qc_uri_sha256) <= CTQuantQCImages.model_fields.keys():
            raise ValueError("质控图与定量记录不一致")
        if set(trace.qc_uri_sha256.values()) != found.keys():
            raise ValueError("科研报告的质控图缺失或内容不一致")
        return {key: found[digest] for key, digest in trace.qc_uri_sha256.items()}
    if not trace.ct_quant or '<figure class="qc-card">' not in research:
        return {}
    # CLI 首次运行保留 .imaging/<任务编号>。单组的运行编号是任务编号前 12 位。
    task = trace.pair_id or trace.run_id
    root = directory.parent.parent / ".imaging"
    if re.fullmatch(r"[0-9a-f]{32}" if trace.pair_id else r"[0-9a-f]{12}", task):
        matches = [
            p for p in root.glob(f"{task}*/quant/*/quant.json")
            if re.fullmatch(r"[0-9a-f]{32}", p.parents[2].name)
        ]
        if len(matches) == 1:
            source = matches[0]
            raw = json.loads(source.read_text(encoding="utf-8"))
            expected = trace.ct_quant.model_dump(mode="json", exclude={"cached", "elapsed_s"})
            if all(raw.get(k) == v for k, v in expected.items()):
                images = CTQuantQCImages(**{
                    f"{key}_png": str(source.parent / f"qc_{key}.png")
                    for key in ("vessels", "esophagus", "lobes")
                })
                quant = trace.ct_quant.model_copy(update={"qc_images": images})
                return qc_image_uris(trace.model_copy(update={"ct_quant": quant}))
    raise ValueError("无法从同一任务核实旧版报告的质控图，请核对原定量缓存")


def read_published_trace(directory: Path, case_id: str, mode: str) -> MDDTrace:
    """检查已发布的五份产物和任务身份。损坏时禁止静默跳过或重采样。"""
    stem = directory / directory.name
    required = [Path(f"{stem}{suffix}") for suffix in (".md", ".html", "_decision.json", "_trace.json")]
    required.append(directory / "clinical.html")
    if any(not p.is_file() or not p.stat().st_size for p in required):
        raise ValueError(f"已发布的结果不完整，请核对目录 {directory}")
    report, research, decision, audit, clinical = required
    trace = MDDTrace.model_validate_json(audit.read_bytes())
    html = research.read_text(encoding="utf-8")
    images = _published_images(trace, directory, html)
    if (
        trace.case_id != case_id or trace.decision.case_id != case_id or trace.case_views.case_id != case_id
        or trace.ablation_mode != mode or trace.decision.ablation_mode != mode
        or trace.metrics.ablation_mode != mode or format_run_stem(trace) != directory.name
        or MDDDecision.model_validate_json(decision.read_bytes()) != trace.decision
        or clinical.read_text(encoding="utf-8") != render_clinical_html(trace)
        or html != render_mdd_html(trace, images=images)
        or report.read_text(encoding="utf-8").strip() != trace.decision.narrative_report_md.strip()
    ):
        raise ValueError(f"已发布结果的病例、组别或决策记录不一致，请核对目录 {directory}")
    return trace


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
    # 产物完整写入后才发布目录，配对续跑可直接识别已经完成的组。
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
        images = qc_image_uris(trace)
        published = trace.model_copy(update={
            "qc_uri_sha256": {key: sha256(uri.encode("ascii")).hexdigest() for key, uri in images.items()}
        })
        (stage / f"{stem}_trace.json").write_text(
            published.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (stage / f"{stem}.html").write_text(
            render_mdd_html(published, images=images),
            encoding="utf-8",
        )
        (stage / "clinical.html").write_text(render_clinical_html(trace), encoding="utf-8")
        stage.rename(run_dir)
    return run_dir
