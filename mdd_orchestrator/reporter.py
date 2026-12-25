"""临床会诊纪要与会诊产物落盘。"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from mdd_orchestrator.html_renderer import qc_image_uris, render_clinical_html, render_mdd_html
from mdd_orchestrator.treatment import treatment_lines
from schemas.mdd_decision import MDDDecision, MDDTrace
from schemas.mdd_state import workup_name
from schemas.protocol import PROTOCOL
from schemas.specialist_opinion import SpecialistOpinion, Specialty
from tools.ct_quant.schema import CTQuantQCImages

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT_ROOT = _REPO_ROOT / "outputs" / "mdd"

_SPECIALTY_LABELS: dict[Specialty, str] = {
    "radiology": "影像科",
    "pulmonology": "呼吸科",
    "rheumatology": "风湿免疫科",
    "pathology": "病理科",
}


def assemble_minutes(
    decision_core: MDDDecision,
    latest_opinions: dict[Specialty, SpecialistOpinion],
    assessment: str,
) -> str:
    """临床栏目只排版，采用末次署名、实际安排和定稿的用药条件。"""
    opinions = {
        _SPECIALTY_LABELS[k]: op.clinical_summary for k, op in latest_opinions.items()
    }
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
    return f"{case_label}_{trace.timestamp}_{trace.ablation_mode}_{trace.run_id}"


def _published_images(trace: MDDTrace, research: str) -> dict[str, str]:
    """按科研记录中的校验值核对内嵌质控图，不依赖原机器的定量缓存。"""
    expected = trace.qc_uri_sha256
    if expected and (not trace.ct_quant or not expected.keys() <= CTQuantQCImages.model_fields.keys()):
        raise ValueError("质控图与定量记录不一致")
    found = {
        sha256(uri.encode("ascii")).hexdigest(): uri
        for uri in re.findall(r'<img src="(data:image/png;base64,[A-Za-z0-9+/]+=*)"', research)
    }
    if set(expected.values()) != found.keys():
        raise ValueError("科研报告的质控图缺失或内容不一致")
    return {key: found[digest] for key, digest in expected.items()}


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
    images = _published_images(trace, html)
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
    """将临床纪要、决策、科研记录和两份 HTML 按协议与组别发布到独立运行目录。"""
    root = output_root if output_root is not None else _DEFAULT_OUTPUT_ROOT
    if root.name != PROTOCOL:
        root = root / PROTOCOL
    stem = format_run_stem(trace)
    run_dir = root / trace.ablation_mode / stem
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    # 产物完整写入后才发布目录，配对续跑可直接识别已经完成的组。
    with TemporaryDirectory(dir=run_dir.parent, prefix=".staging-") as tmp:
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
        read_published_trace(stage, trace.case_id, trace.ablation_mode)
        stage.rename(run_dir)
    return run_dir
