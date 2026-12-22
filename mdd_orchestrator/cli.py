"""ILD-MDD 实验运行入口（支持 VS Code 直接点击运行交互选参，也支持脚本参数批跑）。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import cast
import webbrowser

# 支持直接在 VS Code 点击运行或 python mdd_orchestrator/cli.py 启动
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from intake.run import case_from_payload
from mdd_orchestrator.treatment import treatment_lines
from mdd_orchestrator.workflow import run_mdd_workflow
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
    raise FileNotFoundError(
        f"未找到病例文件 {raw_target!r}（已检查当前路径及 {_DEFAULT_CASES_DIR}）"
    )


_ABLATION_MODES: tuple[AblationMode, ...] = ("A", "A+B", "A+C", "A+B+C")


def _prompt_ablation_mode() -> AblationMode:
    print("\n=== 请选择消融实验模式 ===")
    for idx, mode in enumerate(_ABLATION_MODES, start=1):
        suffix = "（默认基线）" if mode == "A" else ""
        print(f"  {idx}. {mode}{suffix}")
    while True:
        raw = input("输入编号或模式名 [默认 1: A] > ").strip()
        if not raw:
            return "A"
        if raw.isdecimal() and 1 <= int(raw) <= len(_ABLATION_MODES):
            return _ABLATION_MODES[int(raw) - 1]
        normalized = raw.upper().replace(" ", "")
        if normalized in _ABLATION_MODES:
            return cast(AblationMode, normalized)
        print("未匹配到有效模式，请输入 1-4 或 A / A+B / A+C / A+B+C。")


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
        raw = input(f"输入编号或病例名称 [默认 1: {case_files[0].stem}] > ").strip()
        if not raw:
            case_path = case_files[0]
            break
        if raw.isdecimal() and 1 <= int(raw) <= len(case_files):
            case_path = case_files[int(raw) - 1]
            break
        name_hits = [p for p in case_files if raw in {p.stem, p.name}]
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic ILD-MDD team orchestration and generate HTML/JSON/Markdown outputs."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        help="Optional case name (under data/cases/) or path to ild-record/3.1 / CaseViews JSON; omit to launch interactive picker.",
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
    parser.add_argument(
        "--mode",
        choices=("A", "A+B", "A+C", "A+B+C"),
        default=None,
        help="Ablation mode: A, A+B, A+C, or A+B+C (default: A).",
    )
    parser.add_argument("--max-rounds", type=int, default=2, help="Max arbitration rounds (default: 2).")
    parser.add_argument(
        "--max-ct-probes",
        type=int,
        default=None,
        help="Optional max CT probes per radiology recheck (default: unlimited).",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output root directory (default: outputs/mdd).")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive experiment menu.")
    args = parser.parse_args(argv)

    load_dotenv(_REPO_ROOT / ".env", override=False)

    max_rounds = args.max_rounds
    max_ct_probes = args.max_ct_probes

    is_interactive = args.interactive or args.input_file is None
    if is_interactive:
        if not sys.stdin.isatty():
            parser.error("非交互式终端下请提供 input_file 路径或病例名称。")
        input_file, auto_dicom = _interactive_select()
        mode: AblationMode = (
            cast(AblationMode, args.mode) if args.mode is not None else _prompt_ablation_mode()
        )
        dicom_path = None if args.no_dicom else (args.dicom if args.dicom is not None else auto_dicom)
    else:
        mode = cast(AblationMode, args.mode) if args.mode is not None else "A"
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
    if args.no_dicom and case_views is not None:
        case_views.radiology_view.hrct_dicom_path = None
    trace, saved_dir = run_mdd_workflow(
        case_input=case_input,
        case_views=case_views,
        ablation_mode=mode,
        max_rounds=max_rounds,
        max_ct_probes=max_ct_probes,
        output_dir=args.output_dir,
        save_outputs=True,
        on_progress=print,
    )

    decision = trace.decision
    print("\n================ ILD-MDD 会诊完成 ================")
    print(f"病例编号: {decision.case_id} | 消融模式: {decision.ablation_mode} | 决策深度: Stage {decision.final_stage}")
    print(f"深度依据: {decision.stage_rationale}")
    if decision.conclusions:
        print("\n主次诊断结论:")
        for item in decision.conclusions:
            tag = "主" if item.priority == "primary" else "次"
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
