"""ILD-MDD 实验运行入口（支持 VS Code 直接点击运行交互选参，也支持脚本参数批跑）。"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Literal, cast
from uuid import UUID, uuid4
import webbrowser

# 支持直接在 VS Code 点击运行或 python mdd_orchestrator/cli.py 启动
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from intake.run import case_from_payload
from llm.checkpoint import checkpoint_calls
from mdd_orchestrator.treatment import treatment_lines
from mdd_orchestrator.reporter import read_published_trace
from mdd_orchestrator.workflow import PRIVATE_CALLS, PairedRun, run_mdd_workflow
from schemas.case_views import CaseInput, CaseViews, normalize_case_id
from schemas.mdd_decision import MDDTrace
from schemas.mdd_state import AblationMode

_DEFAULT_CASES_DIR = _REPO_ROOT / "data" / "cases"
_DEFAULT_IMAGES_DIR = _REPO_ROOT / "data" / "images"
_CASE_INDEX_FIELDS: tuple[str, ...] = (
    "timestamp",
    "ablation_mode",
    "case_id",
    "source_file",
    "source_record_id",
    "final_stage",
    "run_id",
    "output_dir",
)


def _append_local_case_index(
    *,
    trace: MDDTrace,
    input_file: Path,
    source_record_id: str,
    saved_dir: Path,
) -> Path:
    """将研究编号与原病例文件的对照关系仅追加至 data/case_run_index.csv（不入 outputs/）。"""
    index_path = _DEFAULT_CASES_DIR.parent / "case_run_index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_saved = saved_dir.resolve()
    resolved_root = _REPO_ROOT.resolve()
    try:
        output_dir_text = str(resolved_saved.relative_to(resolved_root))
    except ValueError:
        output_dir_text = str(resolved_saved)

    write_header = not index_path.exists() or index_path.stat().st_size == 0
    if not write_header:
        with index_path.open(encoding="utf-8-sig", newline="") as fp:
            if any(
                row["run_id"] == trace.run_id and row["output_dir"] == output_dir_text
                for row in csv.DictReader(fp)
            ):
                return index_path
    encoding = "utf-8-sig" if write_header else "utf-8"
    with index_path.open("a", encoding=encoding, newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=_CASE_INDEX_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": trace.timestamp,
                "ablation_mode": trace.ablation_mode,
                "case_id": trace.case_id,
                "source_file": input_file.name,
                "source_record_id": source_record_id,
                "final_stage": trace.decision.final_stage,
                "run_id": trace.run_id,
                "output_dir": output_dir_text,
            }
        )
    return index_path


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


_ABLATION_MODES: tuple[AblationMode, ...] = ("A", "A+B", "A+C", "A+B+C")
# 在看到实际答复前锁定 C 的条件预期。A 和 A+B 从不含任何预期的讨论分支启动。
_PAIRED_ORDER: tuple[AblationMode, ...] = ("A+C", "A+B+C", "A", "A+B")


Experiment = AblationMode | Literal["paired"]


def _prompt_ablation_mode() -> Experiment:
    print("\n=== 请选择消融实验模式 ===")
    for idx, mode in enumerate(_ABLATION_MODES, start=1):
        suffix = "（默认基线）" if mode == "A" else ""
        print(f"  {idx}. {mode}{suffix}")
    print("  5. 四组配对消融（共享常规讨论）")
    while True:
        raw = input("输入编号或模式名 [默认 1: A] > ").strip()
        if not raw:
            return "A"
        if raw.isdecimal() and 1 <= int(raw) <= len(_ABLATION_MODES):
            return _ABLATION_MODES[int(raw) - 1]
        normalized = raw.upper().replace(" ", "")
        if normalized in {"5", "PAIRED"}:
            return "paired"
        if normalized in _ABLATION_MODES:
            return cast(AblationMode, normalized)
        print("未匹配到有效模式，请输入 1-5 或 A / A+B / A+C / A+B+C / paired。")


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
    mode: Experiment, max_rounds: int, max_ct_probes: int | None,
    *, process_review: bool = False,
) -> Path:
    """病例及实验条件隔离。目录名和断点均不保存患者文件名或影像路径。"""
    digest = sha256(input_file.read_bytes())
    digest.update(json.dumps([case_id, mode, max_rounds, max_ct_probes]).encode())
    digest.update(b"deliberation-10" if process_review else b"deliberation-11")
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
            stat = path.stat()
            digest.update(
                json.dumps(
                    [
                        str(path.relative_to(image.parent)),
                        stat.st_size,
                        stat.st_mtime_ns,
                    ]
                ).encode()
            )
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
    return (output_dir or _REPO_ROOT / "outputs/mdd") / ".pending" / digest.hexdigest()


def _latest_pending(root: Path) -> Path | None:
    return max(
        (d for d in root.glob("*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime_ns,
        default=None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic ILD-MDD team orchestration and generate HTML/JSON/Markdown outputs."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        help="Optional registration number, case name (under data/cases/) or path to ild-record/3.1 / CaseViews JSON; omit to launch interactive picker.",
    )
    parser.add_argument(
        "--dicom",
        type=Path,
        default=None,
        help="Optional CT DICOM directory or NIfTI file (.nii / .nii.gz); omit to auto-match data/images/<case_name>.",
    )
    parser.add_argument(
        "--no-dicom",
        action="store_true",
        help="Force running without HRCT even if a matching directory/file exists under data/images/.",
    )
    parser.add_argument("--case-id", default=None, help="Optional case ID override.")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--paired", dest="mode", action="store_const", const="paired", help="同一常规会诊派生四组配对消融。")
    experiment.add_argument(
        "--mode",
        choices=_ABLATION_MODES,
        default=None,
        help="Ablation mode: A, A+B, A+C, or A+B+C (default: A).",
    )
    parser.add_argument("--max-rounds", type=int, default=2, help="Max arbitration rounds (default: 2).")
    parser.add_argument("--process-review", action="store_true", help="试验专科分歧与复议变化核查，四组沿用同一协议。")
    parser.add_argument(
        "--max-ct-probes",
        type=int,
        default=None,
        help="每次影像初评或复核的自主补问上限，固定五问另计。默认初评按模型步数限制，复核沿用工具循环上限。",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output root directory (default: outputs/mdd).")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive experiment menu.")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true", help="续跑相同输入与实验条件下最近的未完成任务。")
    restart.add_argument("--fresh", action="store_true", help="全新运行，从原片重算视觉观察和定量，不使用历史断点。")
    args = parser.parse_args(argv)

    load_dotenv(_REPO_ROOT / ".env", override=False)

    max_rounds = args.max_rounds
    max_ct_probes = args.max_ct_probes

    is_interactive = args.interactive or args.input_file is None
    if is_interactive:
        if not sys.stdin.isatty():
            parser.error("非交互式终端下请提供 input_file 路径或病例名称。")
        input_file, auto_dicom = _interactive_select()
        mode: Experiment = (
            cast(Experiment, args.mode) if args.mode is not None else _prompt_ablation_mode()
        )
        dicom_path = None if args.no_dicom else (args.dicom if args.dicom is not None else auto_dicom)
    else:
        mode = cast(Experiment, args.mode) if args.mode is not None else "A"
        input_file = _resolve_case_file(args.input_file)
        dicom_path = (
            None
            if args.no_dicom
            else (args.dicom if args.dicom is not None else _find_matching_dicom(input_file))
        )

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
        max_rounds,
        max_ct_probes,
        process_review=args.process_review,
    )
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
    imaging = root.parent.parent.resolve() / ".imaging" / directory.name
    image_options = {}
    if dicom_path and (args.fresh or imaging.is_dir()):
        from configs.ct_quant_config import load_ct_quant_config
        from configs.ct_reader_config import load_ct_reader_config

        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        imaging.mkdir(mode=0o700, parents=True, exist_ok=True)
        image_options = {
            "ct_config": load_ct_reader_config(cache_dir=imaging / "reader"),
            "ct_quant_config": load_ct_quant_config(cache_dir=imaging / "quant"),
        }
        print("影像使用本次任务的独立目录。" if resume else "本次从原片开始，不使用历史影像缓存。")
    started = time.perf_counter()
    new_requests = 0
    try:
        with PairedRun(directory.name) if mode == "paired" else nullcontext() as paired:
            if paired:
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                (directory / "paired").touch()
                print(f"配对编号 {paired.pair_id}")
            order = _ABLATION_MODES if args.process_review else _PAIRED_ORDER
            for arm in order if paired else (mode,):
                if paired:
                    print(f"\n正在运行配对组 {arm}")
                run_uuid = None if paired else UUID(directory.name)
                if resume:
                    expected = paired.run_id(arm) if paired else directory.name[:12]
                    saved = list((root.parent.parent / arm).glob(f"*_{expected}"))
                    if len(saved) > 1:
                        raise ValueError("同一运行编号存在多份结果，请核对输出目录。")
                    if saved:
                        trace = read_published_trace(saved[0], case_id, arm)
                        if trace.protocol != ("deliberation-10" if args.process_review else "deliberation-11"):
                            raise ValueError("已发布结果的核查协议与当前任务不匹配")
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
                    mode=arm if paired else None,
                    private_labels=PRIVATE_CALLS,
                ):
                    trace, saved_dir = run_mdd_workflow(
                        case_input=case_input,
                        case_views=case_views,
                        ablation_mode=arm,
                        paired=paired,
                        process_review=args.process_review,
                        run_uuid=run_uuid,
                        max_rounds=max_rounds,
                        max_ct_probes=max_ct_probes,
                        output_dir=args.output_dir,
                        save_outputs=True,
                        on_progress=print,
                        **image_options,
                    )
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
                    f"四组配对完成。本次启动新增 {new_requests} 次模型请求，耗时 {time.perf_counter() - started:.1f} 秒。"
                )
    except (Exception, KeyboardInterrupt):
        count = len(list(directory.glob("*.json")))
        if count or mode == "paired" or imaging.is_dir():
            print(
                f"已保留 {count} 项成功调用。重新选择相同病例和模式后回车续跑，命令行可加 --resume。"
            )
        raise
    if directory.exists():
        shutil.rmtree(directory)


def _show_result(
    trace: MDDTrace, saved_dir: Path | None, input_file: Path,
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
            print(f"  - [{tag} | {item.support_strength}] {item.diagnosis}")
    if decision.recommended_workups:
        print("\n建议检查:")
        for workup in decision.recommended_workups:
            note = f" | 可行性: {workup.feasibility_note}" if workup.feasibility_note else ""
            print(f"  - [{workup.priority}] {workup.item}{note}")
    if decision.treatment_guidance is not None:
        print("\n完整治疗方案（Stage 3）:")
        for line in treatment_lines(decision.treatment_guidance):
            print(f"  - {line}")
    if saved_dir is not None:
        index_path = _append_local_case_index(
            trace=trace,
            input_file=input_file,
            source_record_id=source_record_id,
            saved_dir=saved_dir,
        )
        stem = saved_dir.name
        html_path = saved_dir / f"{stem}.html"
        if not html_path.is_file():
            html_path = saved_dir / "report.html"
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
