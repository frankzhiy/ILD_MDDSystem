"""ILD-MDD 实验运行入口（支持 VS Code 直接点击运行交互选参，也支持脚本参数批跑）。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import cast
import webbrowser

# 支持直接在 VS Code 点击运行或 python mdd_orchestrator/cli.py 启动
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from mdd_orchestrator.workflow import run_mdd_workflow
from schemas.case_views import CaseInput, CaseViews
from schemas.mdd_state import AblationMode

_DEFAULT_CASES_DIR = _REPO_ROOT / "data" / "cases"
_DEFAULT_IMAGES_DIR = _REPO_ROOT / "data" / "images"
_ABLATION_MODES: tuple[AblationMode, ...] = ("A", "A+B", "A+C", "A+B+C")


def _choose_index(prompt: str, count: int, *, default: int | None = None) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            return default
        if raw.isdecimal() and 1 <= int(raw) <= count:
            return int(raw) - 1
        print(f"请输入 1 到 {count} 之间的数字编号。")


def _prompt_int(prompt: str, default: int) -> int:
    while True:
        raw = input(f"{prompt} [默认 {default}] > ").strip()
        if not raw:
            return default
        if raw.isdecimal():
            return int(raw)
        print("请输入非负整数。")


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


def _interactive_select() -> tuple[Path, Path | None, AblationMode, int, int, bool]:
    case_files = sorted(
        p for p in _DEFAULT_CASES_DIR.glob("*.txt") if p.is_file()
    )
    if not case_files:
        raise FileNotFoundError(f"未在 {_DEFAULT_CASES_DIR} 找到可用的病例 .txt 文件")

    print("\n=== 请选择病例文本 ===")
    for idx, path in enumerate(case_files, start=1):
        print(f"  {idx}. {path.name}")
    case_path = case_files[_choose_index("选择病例编号 [默认 1] > ", len(case_files), default=0)]

    image_dirs = (
        sorted(p for p in _DEFAULT_IMAGES_DIR.iterdir() if p.is_dir())
        if _DEFAULT_IMAGES_DIR.is_dir()
        else []
    )

    print("\n=== 请选择胸部 HRCT 影像 ===")
    print("  1. 不提供影像（测试真实缺图态）")
    for idx, img_dir in enumerate(image_dirs, start=2):
        print(f"  {idx}. {img_dir.name}")

    default_img_choice = 0
    for idx, img_dir in enumerate(image_dirs, start=1):
        if img_dir.name == case_path.stem:
            default_img_choice = idx
            break
    img_choice = _choose_index(
        f"选择影像编号 [默认 {default_img_choice + 1}] > ",
        len(image_dirs) + 1,
        default=default_img_choice,
    )
    dicom_path = None if img_choice == 0 else image_dirs[img_choice - 1]

    print("\n=== 请选择消融模式 ===")
    for idx, mode in enumerate(_ABLATION_MODES, start=1):
        status = "可用" if mode == "A" else "待接入机制 B/C"
        print(f"  {idx}. {mode}（{status}）")
    mode_idx = _choose_index("选择消融模式 [默认 1] > ", len(_ABLATION_MODES), default=0)
    mode = _ABLATION_MODES[mode_idx]

    max_rounds = _prompt_int("最大仲裁讨论轮次 max_rounds", 2)
    max_ct_probes = _prompt_int("影像 Pass 2 单轮 CT 追问上限 max_ct_probes", 3)
    reuse_cache = _prompt_yes_no("是否复用已有 intake / CT 缓存？", default=True)
    return case_path, dicom_path, mode, max_rounds, max_ct_probes, reuse_cache


def _load_input(
    input_file: Path,
    *,
    dicom_path: Path | None,
    case_id_override: str | None,
) -> tuple[CaseInput | None, CaseViews | None]:
    raw_text = input_file.read_text(encoding="utf-8")
    if input_file.suffix.lower() == ".json":
        views = CaseViews.model_validate_json(raw_text)
        if case_id_override:
            views = views.model_copy(update={"case_id": case_id_override})
        if dicom_path is not None:
            views = views.model_copy(
                update={
                    "radiology_view": views.radiology_view.model_copy(
                        update={"hrct_dicom_path": str(dicom_path)}
                    )
                }
            )
        return None, views

    case_id = case_id_override or input_file.stem
    return (
        CaseInput(
            case_id=case_id,
            raw_text=raw_text,
            hrct_dicom_path=str(dicom_path) if dicom_path is not None else None,
        ),
        None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic ILD-MDD team orchestration and generate HTML/JSON/Markdown outputs."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to case .txt or CaseViews *_views.json; omit to launch interactive menu.",
    )
    parser.add_argument(
        "--dicom",
        type=Path,
        default=None,
        help="Optional CT DICOM directory or NIfTI file (.nii / .nii.gz).",
    )
    parser.add_argument("--case-id", default=None, help="Optional case ID override.")
    parser.add_argument(
        "--mode",
        choices=_ABLATION_MODES,
        default="A",
        help="Ablation mode (default: A).",
    )
    parser.add_argument("--max-rounds", type=int, default=2, help="Max arbitration rounds (default: 2).")
    parser.add_argument("--max-ct-probes", type=int, default=3, help="Max CT probes per radiology recheck (default: 3).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output root directory (default: outputs/mdd).")
    parser.add_argument("--intake-cache-dir", type=Path, default=None, help="Optional intake cache directory.")
    parser.add_argument("--force-refresh-intake", action="store_true", help="Ignore existing intake cache.")
    parser.add_argument("--no-ct-cache", action="store_true", help="Disable ct_reader disk cache.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive experiment menu.")
    args = parser.parse_args(argv)

    load_dotenv(_REPO_ROOT / ".env", override=False)

    is_interactive = args.interactive or args.input_file is None
    if is_interactive:
        if not sys.stdin.isatty():
            parser.error("非交互式终端下请提供 input_file 路径。")
        (
            input_file,
            dicom_path,
            mode,
            max_rounds,
            max_ct_probes,
            reuse_cache,
        ) = _interactive_select()
        use_ct_cache = reuse_cache
        force_refresh_intake = not reuse_cache
    else:
        input_file = args.input_file
        dicom_path = args.dicom
        mode = cast(AblationMode, args.mode)
        max_rounds = args.max_rounds
        max_ct_probes = args.max_ct_probes
        use_ct_cache = not args.no_ct_cache
        force_refresh_intake = args.force_refresh_intake

    case_input, case_views = _load_input(
        input_file,
        dicom_path=dicom_path,
        case_id_override=args.case_id,
    )
    trace, saved_dir = run_mdd_workflow(
        case_input=case_input,
        case_views=case_views,
        ablation_mode=mode,
        max_rounds=max_rounds,
        max_ct_probes=max_ct_probes,
        intake_cache_dir=args.intake_cache_dir,
        output_dir=args.output_dir,
        save_outputs=True,
        use_ct_cache=use_ct_cache,
        force_refresh_intake=force_refresh_intake,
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
            print(f"  - [{workup.priority}] {workup.item}")
    if saved_dir is not None:
        html_path = saved_dir / "report.html"
        print("\n生成产物:")
        print(f"  - 离线交互报告 (HTML): {html_path}")
        print(f"  - 结构化决策 (JSON):  {saved_dir / 'decision.json'}")
        print(f"  - 临床会诊纪要 (MD):   {saved_dir / 'report.md'}")
        print(f"  - 全链路留痕 (Trace):  {saved_dir / 'trace.json'}")
        if is_interactive and html_path.is_file():
            if _prompt_yes_no("\n是否在浏览器中打开离线报告 report.html？", default=True):
                webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n运行已中断。")
