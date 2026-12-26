"""ILD-MDD 实验运行入口（支持 VS Code 直接点击运行交互选参，也支持脚本参数批跑）。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
import time
from typing import Literal
from uuid import UUID, uuid4
import webbrowser

# 支持直接在 VS Code 点击运行或 python mdd_orchestrator/cli.py 启动
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from intake.run import case_from_payload
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator import meta_run
from mdd_orchestrator.treatment import treatment_lines
from mdd_orchestrator.reporter import read_published_trace
from mdd_orchestrator.workflow import PairedRun, run_mdd_workflow
from schemas.case_views import CaseInput, CaseViews, normalize_case_id
from schemas.mdd_decision import MDDTrace
from schemas.metacognition import MetaBudget
from schemas.strategies import METHODS
from schemas.protocol import AblationMode, GROUPS, PROTOCOL, SHARED_CALLS

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CASES_DIR = _REPO_ROOT / "data" / "cases"
_DEFAULT_IMAGES_DIR = _REPO_ROOT / "data" / "images"


def _append_local_case_index(
    *,
    trace: MDDTrace,
    input_file: Path,
    source_record_id: str,
    saved_dir: Path,
) -> Path:
    """原文件与研究编号的对照表仅写入本地私有目录。"""
    directory = _DEFAULT_CASES_DIR.parent
    directory.mkdir(parents=True, exist_ok=True)
    resolved = saved_dir.resolve()
    try:
        output = resolved.relative_to(_REPO_ROOT.resolve())
    except ValueError:
        output = resolved
    return meta_run.index(directory, trace, input_file, source_record_id, str(output))


def _prompt_yes_no(prompt: str, *, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{prompt} {suffix} > ").strip().lower()
        if not raw:
            return default
        if raw in {"y", "yes", "是"}:
            return True
        if raw in {"n", "no", "否"}:
            return False
        print("请输入 y 或 n。")


def _find_matching_dicom(case_path: Path) -> Path | None:
    """在 data/images/ 下按病例文件名（stem）自动匹配同名 DICOM 目录或 NIfTI 文件。"""
    if not _DEFAULT_IMAGES_DIR.is_dir():
        return None
    stem = case_path.stem
    candidate_dir = _DEFAULT_IMAGES_DIR / stem
    if candidate_dir.is_dir():
        return candidate_dir
    for ext in (".nii.gz", ".nii"):
        candidate_file = _DEFAULT_IMAGES_DIR / f"{stem}{ext}"
        if candidate_file.is_file():
            return candidate_file
    return None


def _resolve_case_file(raw_target: str) -> Path:
    """支持直接传入完整路径或 data/cases/ 下的病例名称（可省略 .json）。"""
    direct = Path(raw_target)
    if direct.is_file():
        return direct
    for candidate in (
        _DEFAULT_CASES_DIR / raw_target,
        _DEFAULT_CASES_DIR / f"{raw_target}.json",
    ):
        if candidate.is_file():
            return candidate
    if raw_target.isdecimal():
        matches = [p for p in _DEFAULT_CASES_DIR.glob("*.json") if p.stem.rpartition(" ")[2] == raw_target]
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError(
        f"未找到病例文件 {raw_target!r}（已检查当前路径及 {_DEFAULT_CASES_DIR}）"
    )


Experiment = AblationMode | Literal["paired"]

# 同一组参数用于单例显示和批量转发。0 表示明确不给额度，只有省略才沿用协议默认值。
_LIMIT_NAMES = {
    "max_rounds": "常规仲裁轮次",
    "max_ct_probes": "单次影像复核补问",
    "max_batches": "行动批次",
    "max_reselect": "每次决策的无效任务重选",
    "max_model_requests": "每个角色单次调用的模型请求数",
}


def _add_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", choices=(PROTOCOL,), default=PROTOCOL, help="会诊协议。")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--paired", dest="mode", action="store_const", const="paired",
                            help="五组配对运行，共享独立初评。")
    experiment.add_argument("--pair", nargs=2, choices=tuple(GROUPS), metavar=("A", "B"),
                            help="只配对两个不同组，按指定顺序运行，共享独立初评。")
    experiment.add_argument("--mode", choices=tuple(GROUPS), help="单组运行，默认 full。")
    limits = parser.add_argument_group(
        "可选上限", "默认不限。前四项可设为 0，单次模型请求上限须为正数。"
    )
    for name, label in _LIMIT_NAMES.items():
        help_text = label + "上限。"
        if name == "max_ct_probes":
            help_text += "只限制每次定向复核，不影响初评固定阅片。"
        limits.add_argument("--" + name.replace("_", "-"), type=int, help=help_text)
    parser.add_argument("--disable-strategy", choices=METHODS, action="append", default=[],
                        help="禁用指定策略，可重复。")


def _experiment_groups(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, interactive: bool = False,
) -> tuple[str, tuple[AblationMode, ...]]:
    if args.pair:
        first, second = args.pair
        if first == second:
            parser.error("--pair 需要两个不同组。")
        return f"pair-{first}-{second}", (first, second)
    mode = args.mode or (_prompt_ablation_mode() if interactive else "full")
    return mode, tuple(GROUPS) if mode == "paired" else (mode,)


def _experiment_budget(parser: argparse.ArgumentParser, args: argparse.Namespace) -> MetaBudget:
    if any(v is not None and v < 0 for v in (args.max_rounds, args.max_ct_probes)):
        parser.error("轮次和影像预算不能为负数。")
    try:
        return MetaBudget(
            strategies=tuple(s for s in METHODS if s not in args.disable_strategy),
            max_batches=args.max_batches,
            max_reselect=args.max_reselect,
            max_model_requests=args.max_model_requests,
        )
    except ValueError as exc:
        parser.error(str(exc))


def _prompt_ablation_mode() -> Experiment:
    print("\n=== 请选择会诊组 ===")
    items = (*GROUPS, "paired")
    for number, mode in enumerate(items, 1):
        title = GROUPS[mode].title if mode != "paired" else "五组配对（共享独立初评）"
        print(f"  {number}. {mode} {title}")
    while True:
        raw = input("输入编号或组名 [默认 full] > ").strip().casefold() or "full"
        if raw.isdecimal() and 1 <= int(raw) <= len(items):
            return items[int(raw) - 1]
        if raw in items:
            return raw
        print("未匹配到组名，请输入菜单中的编号。")


def _interactive_select() -> tuple[Path, Path | None]:
    case_files = sorted(
        p for p in _DEFAULT_CASES_DIR.glob("*.json") if p.is_file()
    )
    if not case_files:
        raise FileNotFoundError(f"未在 {_DEFAULT_CASES_DIR} 找到可用的病例 .json 文件")

    matched_map = {p: _find_matching_dicom(p) for p in case_files}

    print("\n=== 请选择要运行的病例（自动匹配 data/images/ 同名影像）===")
    for idx, path in enumerate(case_files, start=1):
        img_status = "[已匹配同名影像]" if matched_map[path] is not None else "[未找到同名影像，将按无图态运行]"
        print(f"  {idx}. {path.stem}  {img_status}")

    while True:
        raw = input(f"输入序号、登记号或病例名称 [默认 1: {case_files[0].stem}] > ").strip()
        if not raw:
            case_path = case_files[0]
            break
        if raw.isdecimal() and not raw.startswith("0") and 1 <= int(raw) <= len(case_files):
            case_path = case_files[int(raw) - 1]
            break
        name_hits = [p for p in case_files if raw in {p.stem, p.name} or (raw.isdecimal() and p.stem.rpartition(" ")[2] == raw)]
        if len(name_hits) == 1:
            case_path = name_hits[0]
            break
        print(f"未匹配到唯一病例，请输入 1 到 {len(case_files)} 的编号或完整病例名称。")

    dicom_path = matched_map[case_path]
    print(f"\n已选择病例: {case_path}")
    print(f"匹配影像:   {dicom_path if dicom_path is not None else '无（无图态）'}")
    return case_path, dicom_path


def _load_input(
    input_file: Path,
    *,
    dicom_path: Path | None,
    case_id_override: str | None,
) -> tuple[CaseInput | None, CaseViews | None]:
    payload = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"输入 JSON 顶层必须是对象: {input_file}")
    if "schema" in payload:
        return case_from_payload(
            payload, case_id=case_id_override,
            hrct_dicom_path=str(dicom_path) if dicom_path is not None else None,
        ), None

    views = CaseViews.model_validate(payload)
    if case_id_override:
        views.case_id = normalize_case_id(case_id_override)
    if dicom_path is not None:
        views = views.model_copy(
            update={
                "radiology_view": views.radiology_view.model_copy(
                    update={"hrct_dicom_path": str(dicom_path)}
                )
            }
        )
    return None, views


def _checkpoint_root(
    output_dir: Path | None, input_file: Path, image: Path | None, case_id: str,
    mode: str, max_rounds: int | None, max_ct_probes: int | None,
    *, budget: MetaBudget,
) -> Path:
    """病例及实验条件隔离。目录名和断点均不保存患者文件名或影像路径。"""
    digest = sha256(input_file.read_bytes())
    digest.update(json.dumps([case_id, mode, max_rounds, max_ct_probes]).encode())
    output = (output_dir or _REPO_ROOT / "outputs/mdd") / PROTOCOL
    endpoints = [os.environ.get(name, "").strip() for name in
                 ("APIYI_BASE_URL", "OLLAMA_BASE_URL", "RAGFLOW_BASE_URL")]
    digest.update(json.dumps([PROTOCOL, budget.model_dump(), endpoints], sort_keys=True).encode())
    if image:
        files = (
            [image]
            if image.is_file()
            else sorted(
                p
                for p in image.rglob("*")
                if p.is_file() and not p.name.startswith(".")
            )
        )
        digest.update(str(image.resolve()).encode())
        for path in files:
            digest.update(path.relative_to(image.parent).as_posix().encode() + b"\0")
            with path.open("rb") as fp:
                digest.update(file_digest(fp, "sha256").digest())
    # 业务逻辑和输出契约也决定断点兼容性。只读取项目源码，不访问权重或病例目录。
    for folder, glob in (
        *((name, "**/*.py") for name in (
            "agents", "configs", "intake", "llm", "mdd_orchestrator", "schemas", "tools",
        )),
        ("configs", "**/*.yaml"),
        ("agents", "**/*.md"),
        ("mdd_orchestrator/prompts", "*.md"),
    ):
        for path in sorted((_REPO_ROOT / folder).glob(glob)):
            digest.update(path.relative_to(_REPO_ROOT).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return output / ".pending" / digest.hexdigest()


def _latest_pending(root: Path) -> Path | None:
    return max(
        (d for d in root.glob("*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime_ns,
        default=None,
    )


def main(argv: list[str] | None = None, *, expected_digest: str | None = None) -> None:
    parser = argparse.ArgumentParser(description="运行 ILD-MDD 会诊，生成临床纪要、科研记录和离线报告。")
    parser.add_argument("input_file", nargs="?", help="登记号、病例名称或病例 JSON 路径。省略时进入交互菜单。")
    parser.add_argument("--dicom", type=Path, help="指定 DICOM 目录或 NIfTI 文件。默认自动匹配同名影像。")
    parser.add_argument("--no-dicom", action="store_true", help="明确无图运行，忽略指定、自动匹配或内嵌的影像。")
    parser.add_argument("--case-id", help="指定研究编号。")
    _add_experiment_args(parser)
    parser.add_argument("--output-dir", type=Path, help="输出根目录，默认 outputs/mdd。")
    parser.add_argument("--interactive", action="store_true", help="打开交互菜单。")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true", help="续跑相同输入与实验条件下最近的未完成任务。")
    restart.add_argument("--fresh", action="store_true", help="全新运行，从原片重算视觉观察和定量，不复用已完成调用。")
    args = parser.parse_args(argv)

    budget = _experiment_budget(parser, args)
    load_dotenv(_REPO_ROOT / ".env", override=False)

    is_interactive = args.interactive or args.input_file is None
    if is_interactive:
        if not sys.stdin.isatty():
            parser.error("非交互式终端下请提供 input_file 路径或病例名称。")
        input_file, auto_dicom = _interactive_select()
    else:
        input_file = _resolve_case_file(args.input_file)
        auto_dicom = None if args.no_dicom or args.dicom else _find_matching_dicom(input_file)
    mode, arms = _experiment_groups(parser, args, interactive=is_interactive)
    dicom_path = None if args.no_dicom else args.dicom or auto_dicom

    case_input, case_views = _load_input(
        input_file,
        dicom_path=dicom_path,
        case_id_override=args.case_id,
    )
    source_record_id = (
        str(case_input.record_json.get("record_id") or "").strip()
        if case_input is not None
        else ""
    )
    if case_views is not None:
        if args.no_dicom:
            case_views.radiology_view.hrct_dicom_path = None
        elif case_views.radiology_view.hrct_dicom_path:
            dicom_path = Path(case_views.radiology_view.hrct_dicom_path)
    if dicom_path is not None and not dicom_path.exists():
        parser.error("指定的影像路径不存在，请核对路径或明确选择无图运行。")
    case_id = case_input.case_id if case_input is not None else case_views.case_id
    root = _checkpoint_root(
        args.output_dir,
        input_file,
        dicom_path,
        case_id,
        mode,
        args.max_rounds,
        args.max_ct_probes,
        budget=budget,
    )
    if expected_digest and root.name != expected_digest:
        parser.error("批次预检后输入或实验条件发生变化，请重新核对任务。")
    pending = _latest_pending(root)
    if args.resume and not pending:
        parser.error(
            "没有匹配当前病例、影像和实验配置的断点。可去掉 --resume 全新运行。"
        )
    resume = args.resume or (
        is_interactive
        and not args.fresh
        and pending is not None
        and _prompt_yes_no(f"发现病例 {case_id} 的 {mode} 未完成任务，是否继续？")
    )
    directory = pending if resume and pending else root / uuid4().hex
    output_dir = root.parent.parent
    imaging = output_dir.resolve() / ".imaging" / directory.name
    print(f"{PROTOCOL} {mode} · 任务 {root.name[:16]} · 可用策略 {', '.join(budget.strategies) or '无'}")
    limits = []
    for name, label in _LIMIT_NAMES.items():
        value = getattr(args, name)
        limits.append(f"{label} {value if value is not None else '不限'}")
    print("上限 · " + " · ".join(limits))
    started = time.perf_counter()
    new_requests = 0
    try:
        with (
            meta_run.task(directory, resume=resume, mode=mode) as progress,
            PairedRun(directory.name) if len(arms) > 1 else nullcontext() as paired,
        ):
            ct_options = {}
            if dicom_path:
                from configs.ct_quant_config import load_ct_quant_config
                from configs.ct_reader_config import load_ct_reader_config

                imaging.mkdir(mode=0o700, parents=True, exist_ok=True)
                ct_options.update(
                    ct_config=load_ct_reader_config(cache_dir=imaging / "initial"),
                    ct_quant_config=load_ct_quant_config(cache_dir=imaging / "quant"),
                )
                print("继续使用本次任务的影像目录。" if resume else "本次使用独立影像目录，从原片开始。")
            if paired:
                print(f"配对编号 {paired.pair_id}")
            for arm in arms:
                progress["arm"] = arm
                if paired:
                    print(f"\n正在运行配对组 {arm}")
                expected = paired.run_id(arm) if paired else directory.name[:12]
                if resume:
                    saved = list((output_dir / arm).glob(f"*_{expected}"))
                    if len(saved) > 1:
                        raise ValueError("同一运行编号存在多份结果，请核对输出目录。")
                    if saved:
                        trace = read_published_trace(saved[0], case_id, arm)
                        meta_run.verify_trace(trace, digest=root.name, paired=bool(paired))
                        if trace.pair_id != (paired.pair_id if paired else None) or trace.run_id != expected:
                            raise ValueError("已发布结果与当前任务编号不匹配")
                        _append_local_case_index(
                            trace=trace,
                            input_file=input_file,
                            source_record_id=source_record_id,
                            saved_dir=saved[0],
                        )
                        print(f"已完成，保留原结果 {saved[0]}")
                        continue
                with checkpoint_calls(
                    directory,
                    mode=arm,
                    shared_labels=SHARED_CALLS if paired else frozenset(),
                ):
                    trace, saved_dir = run_mdd_workflow(
                        case_input=case_input,
                        case_views=case_views,
                        ablation_mode=arm,
                        paired=paired,
                        protocol=args.protocol,
                        budget=budget,
                        task_digest=root.name,
                        run_uuid=None if paired else UUID(directory.name),
                        max_rounds=args.max_rounds,
                        max_ct_probes=args.max_ct_probes,
                        output_dir=output_dir,
                        save_outputs=True,
                        on_progress=print,
                        **ct_options,
                    )
                meta_run.verify_trace(trace, digest=root.name, paired=bool(paired))
                if (trace.run_id != expected or trace.ablation_mode != arm or not saved_dir
                        or trace.case_id != case_id or trace.pair_id != (paired.pair_id if paired else None)):
                    raise ValueError("实际发布的结果与任务身份不一致")
                new_requests += trace.metrics.new_llm_requests
                _show_result(
                    trace,
                    saved_dir,
                    input_file,
                    source_record_id,
                    is_interactive and not paired,
                )
            if paired:
                print(
                    f"{len(arms)} 组配对完成。本次启动新增 {new_requests} 次模型请求，耗时 {time.perf_counter() - started:.1f} 秒。"
                )
    except (Exception, KeyboardInterrupt):
        count = len(list(directory.glob("*.json")))
        if directory.is_dir():
            print(
                f"已保留 {count} 项成功调用。重新选择相同病例和模式后回车续跑，命令行可加 --resume。"
            )
        raise


def _show_result(
    trace: MDDTrace, saved_dir: Path, input_file: Path,
    source_record_id: str, is_interactive: bool,
) -> None:
    decision = trace.decision
    print("\n================ ILD-MDD 会诊完成 ================")
    print(f"病例编号: {decision.case_id} | 消融模式: {decision.ablation_mode} | 决策深度: Stage {decision.final_stage}")
    print(f"深度依据: {decision.stage_rationale}")
    restored = sum(call.restored for call in trace.metrics.llm_calls)
    if restored:
        print(f"本次续跑使用了 {restored} 项已完成调用。")
    print(f"本次新增 {trace.metrics.new_llm_requests} 次模型请求。")
    if trace.pair_id:
        print(f"组内共享 {sum(bool(c.shared_from) for c in trace.metrics.llm_calls)} 项调用。")
    if trace.raw_ct_observations:
        hits = sum(obs.cached for obs in trace.raw_ct_observations)
        print(f"视觉观察 {len(trace.raw_ct_observations)} 条，其中读取缓存 {hits} 条。")
    if trace.ct_quant:
        print("定量测量来自缓存。" if trace.ct_quant.cached else "定量测量来自原片计算。")
    if decision.working_pattern:
        print(f"影像模式: {decision.working_pattern}")
    if decision.conclusions:
        print("\n主次诊断结论:")
        for item in decision.conclusions:
            tag = {"primary": "主", "secondary": "次", "phenotype": "肺部病变"}[item.priority]
            print(f"  - [{tag}] {item.diagnosis}")
    if decision.recommended_workups:
        print("\n建议检查:")
        for workup in decision.recommended_workups:
            note = f" | 可行性: {workup.feasibility_note}" if workup.feasibility_note else ""
            print(f"  - [{workup.priority}] {workup.item}{note}")
    if decision.treatment_guidance is not None:
        print("\n完整治疗方案（Stage 3）:")
        for line in treatment_lines(decision.treatment_guidance):
            print(f"  - {line}")
    index_path = _append_local_case_index(
        trace=trace,
        input_file=input_file,
        source_record_id=source_record_id,
        saved_dir=saved_dir,
    )
    stem = saved_dir.name
    html_path = saved_dir / f"{stem}.html"
    print("\n生成产物:")
    print(f"  - 临床盲评页 (HTML):   {saved_dir / 'clinical.html'}")
    print(f"  - 离线交互报告 (HTML): {html_path}")
    print(f"  - 结构化决策 (JSON):  {saved_dir / f'{stem}_decision.json'}")
    print(f"  - 临床会诊纪要 (MD):   {saved_dir / f'{stem}.md'}")
    print(f"  - 全链路留痕 (Trace):  {saved_dir / f'{stem}_trace.json'}")
    print(f"  - 本地病例对照表 (仅本地敏感索引): {index_path}")
    if is_interactive and html_path.is_file():
        if _prompt_yes_no(f"\n是否在浏览器中打开离线报告 {html_path.name}？", default=True):
            webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n运行已中断。")
