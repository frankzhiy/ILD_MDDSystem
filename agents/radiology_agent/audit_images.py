"""只读批量 DICOM 影像预检脚本（与 tools/ct_input.py 共用同一选片逻辑）。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Literal

# 支持直接点击或 python agents/radiology_agent/audit_images.py 启动
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pydantic import BaseModel, Field

from tools.ct_input import DicomSeriesInfo, SeriesParameters, StudyAuditReport, inspect_dicom_directory

_DEFAULT_IMAGES_DIR = _REPO_ROOT / "data" / "images"
_DEFAULT_CASES_DIR = _REPO_ROOT / "data" / "cases"

AuditStatus = Literal["OK", "WARN", "ERROR"]


class CaseAuditEntry(BaseModel):
    """单个影像目录（或缺失影像的病例）的审计条目。"""

    name: str
    status: AuditStatus
    matched_case: bool | None = None
    issues: list[str] = Field(default_factory=list)
    report: StudyAuditReport | None = None


def _match_image_path(case_path: Path, images_dir: Path) -> Path | None:
    if not images_dir.is_dir():
        return None
    stem = case_path.stem
    candidate_dir = images_dir / stem
    if candidate_dir.is_dir():
        return candidate_dir
    for ext in (".nii.gz", ".nii"):
        candidate_file = images_dir / f"{stem}{ext}"
        if candidate_file.is_file():
            return candidate_file
    return None


def _effective_mm(params: SeriesParameters) -> float | None:
    vals = [v for v in (params.thickness_mm, params.spacing_mm) if v is not None]
    return max(vals) if vals else None


def classify_study_report(
    name: str,
    report: StudyAuditReport,
    *,
    matched_case: bool | None = None,
) -> CaseAuditEntry:
    """将 StudyAuditReport 判定为 OK / WARN / ERROR 并汇总可读告警。"""
    if report.error:
        return CaseAuditEntry(
            name=name,
            status="ERROR",
            matched_case=matched_case,
            issues=[report.error],
            report=report,
        )

    issues: list[str] = list(report.warnings)
    vis = report.visual_series
    qnt = report.quant_series
    assert vis is not None and qnt is not None
    vp, qp = vis.parameters, qnt.parameters

    # 1. 层厚偏厚（> 3.0 mm）
    for role, params in (("视觉", vp), ("定量", qp)):
        eff = _effective_mm(params)
        if eff is not None and eff > 3.0:
            issues.append(
                f"{role}序列 {params.number} 仅厚层（层厚 {params.thickness_mm:g} mm，间距 {params.spacing_mm or '未知'} mm）"
            )

    # 2. 视觉序列非肺核/锐利核
    if vp.kernel_type not in ("肺核", "锐利核"):
        issues.append(
            f"视觉序列 {vp.number} 重建核为 {vp.kernel or '未标注'}（{vp.kernel_type}），无同档或更优肺核/锐利核"
        )

    # 3. 核名未分类
    for role, params in (("视觉", vp), ("定量", qp)):
        if params.kernel_type == "未分类":
            issues.append(f"{role}序列 {params.number} 重建核 {params.kernel or '空'} 未分类")

    # 4. 排除了非胸部序列
    non_chest_excluded = [
        item for item in report.excluded if "非胸部" in item.reason or "肺含气容积过低" in item.reason
    ]
    if non_chest_excluded:
        nums = "、".join(item.number for item in non_chest_excluded)
        issues.append(f"已排除 {len(non_chest_excluded)} 个非胸部序列（{nums}）")

    # 5. 对比剂标记
    contrast_notes: list[str] = []
    for role, params in (("视觉", vp), ("定量", qp)):
        if "对比剂" in params.acquisition:
            contrast_notes.append(f"{role}序列 {params.number}: {params.acquisition}")
    if not contrast_notes and any("对比剂" in alt.acquisition for alt in vis.alternatives):
        contrast_notes.append("同次检查备选序列含对比剂记录")
    if contrast_notes:
        issues.append("检测到对比剂线索（" + "；".join(contrast_notes) + "）")

    # 6. 物理呼气判定 / 局部视野 / 非原生轴位 / 间距不均
    for role, params in (("视觉", vp), ("定量", qp)):
        if params.is_local_fov:
            issues.append(
                f"{role}序列 {params.number} 为局部小视野或短扫描（FOV={params.fov_mm} mm, Z={params.z_span_mm} mm）"
            )
        if not params.plane.startswith("轴位") or "重建" in params.plane:
            issues.append(f"{role}序列 {params.number} 非原生轴位（{params.plane}）")
        if params.spacing_source in ("位置中位数，间距不均", "层面位置重复"):
            issues.append(f"{role}序列 {params.number} 间距异常（{params.spacing_source}）")

    status: AuditStatus = "WARN" if issues else "OK"
    return CaseAuditEntry(
        name=name,
        status=status,
        matched_case=matched_case,
        issues=issues,
        report=report,
    )


def audit_dataset(
    images_dir: Path,
    *,
    cases_dir: Path | None = _DEFAULT_CASES_DIR,
    only_case: str | None = None,
) -> tuple[list[CaseAuditEntry], list[str], list[str]]:
    """执行只读批量预检，返回 (审计条目列表, 缺图病例名, 多余影像目录名)。"""
    resolved_images = Path(images_dir).expanduser().resolve()
    if not resolved_images.is_dir():
        raise FileNotFoundError(f"影像目录不存在: {resolved_images}")

    if only_case is not None:
        target = resolved_images / only_case
        if not target.is_dir():
            raise FileNotFoundError(f"未找到指定病例影像目录: {target}")
        img_dirs = [target]
    else:
        img_dirs = sorted(p for p in resolved_images.iterdir() if p.is_dir() and not p.name.startswith("."))

    matched_case_names: set[str] = set()
    missing_image_cases: list[str] = []
    unmatched_image_dirs: list[str] = []

    if cases_dir is not None and only_case is None:
        resolved_cases = Path(cases_dir).expanduser().resolve()
        if resolved_cases.is_dir():
            case_files = sorted(p for p in resolved_cases.glob("*.json") if p.is_file())
            matched_dir_names: set[str] = set()
            for cf in case_files:
                matched = _match_image_path(cf, resolved_images)
                if matched is None:
                    missing_image_cases.append(cf.stem)
                else:
                    matched_case_names.add(matched.name)
                    matched_dir_names.add(matched.name)
            unmatched_image_dirs = [d.name for d in img_dirs if d.name not in matched_dir_names]

    entries: list[CaseAuditEntry] = []
    if cases_dir is not None and only_case is None:
        for missing_name in missing_image_cases:
            entries.append(
                CaseAuditEntry(
                    name=missing_name,
                    status="ERROR",
                    matched_case=True,
                    issues=["病例 JSON 未在影像目录中匹配到同名 DICOM 目录或 NIfTI 文件"],
                    report=None,
                )
            )

    for d in img_dirs:
        report = inspect_dicom_directory(d)
        matched_flag: bool | None = (d.name in matched_case_names) if (cases_dir is not None and only_case is None) else None
        entries.append(classify_study_report(d.name, report, matched_case=matched_flag))

    return entries, missing_image_cases, unmatched_image_dirs


def _format_series_brief(info: DicomSeriesInfo | None) -> str:
    if info is None:
        return "-"
    p = info.parameters
    thick = f"{p.thickness_mm:g}" if p.thickness_mm is not None else "?"
    space = f"{p.spacing_mm:g}" if p.spacing_mm is not None else "?"
    return f"#{p.number} {thick}/{space}mm {p.kernel or '无核'}({p.kernel_type}) {p.frames}帧 [{p.acquisition}]"


def _write_csv(entries: list[CaseAuditEntry], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "status",
        "matched_case",
        "study_count",
        "study_dates",
        "kept_count",
        "excluded_count",
        "visual_series",
        "visual_basis",
        "quant_series",
        "quant_basis",
        "issues",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            rep = entry.report
            writer.writerow(
                {
                    "name": entry.name,
                    "status": entry.status,
                    "matched_case": "" if entry.matched_case is None else str(entry.matched_case),
                    "study_count": rep.study_count if rep else 0,
                    "study_dates": ";".join(rep.study_dates) if rep else "",
                    "kept_count": rep.kept_count if rep else 0,
                    "excluded_count": len(rep.excluded) if rep else 0,
                    "visual_series": _format_series_brief(rep.visual_series) if rep else "",
                    "visual_basis": rep.visual_series.selection_basis if (rep and rep.visual_series) else "",
                    "quant_series": _format_series_brief(rep.quant_series) if rep else "",
                    "quant_basis": rep.quant_series.selection_basis if (rep and rep.quant_series) else "",
                    "issues": " | ".join(entry.issues),
                }
            )


def _print_report(
    entries: list[CaseAuditEntry],
    missing_image_cases: list[str],
    unmatched_image_dirs: list[str],
    *,
    only_issues: bool,
) -> None:
    ok_count = sum(1 for e in entries if e.status == "OK")
    warn_count = sum(1 for e in entries if e.status == "WARN")
    err_count = sum(1 for e in entries if e.status == "ERROR")

    print("=== DICOM 影像批量预检汇总 ===")
    print(f"总条目: {len(entries)} | OK: {ok_count} | WARN: {warn_count} | ERROR: {err_count}")
    if missing_image_cases:
        print(f"缺图病例 JSON ({len(missing_image_cases)}): {', '.join(missing_image_cases)}")
    if unmatched_image_dirs:
        print(f"未匹配病例 JSON 的影像目录 ({len(unmatched_image_dirs)}): {', '.join(unmatched_image_dirs)}")

    flagged = [e for e in entries if e.status in ("ERROR", "WARN")]
    if flagged:
        print("\n=== WARN / ERROR 详情 ===")
        for entry in flagged:
            rep = entry.report
            print(f"\n[{entry.status}] {entry.name}")
            if rep is not None:
                print(
                    f"  检查数: {rep.study_count} ({', '.join(rep.study_dates) or '-'}) | "
                    f"保留胸部序列: {rep.kept_count} | 排除: {len(rep.excluded)}"
                )
                if rep.visual_series is not None:
                    print(f"  视觉选中: {_format_series_brief(rep.visual_series)} | {rep.visual_series.selection_basis}")
                if rep.quant_series is not None:
                    print(f"  定量选中: {_format_series_brief(rep.quant_series)} | {rep.quant_series.selection_basis}")
                if rep.excluded:
                    for ex in rep.excluded:
                        desc = ex.description or "-"
                        print(f"  - 排除 #{ex.number} ({ex.plane}, {ex.frames}帧, {desc}): {ex.reason}")
            for issue in entry.issues:
                print(f"  ! {issue}")

    table_entries = flagged if only_issues else entries
    if table_entries:
        print("\n=== 汇总表 ===")
        print(f"{'状态':<6} {'目录/病例':<18} {'视觉选中':<46} {'定量选中':<46} {'说明'}")
        print("-" * 136)
        for entry in table_entries:
            rep = entry.report
            vis_txt = _format_series_brief(rep.visual_series) if rep else "-"
            qnt_txt = _format_series_brief(rep.quant_series) if rep else "-"
            note = "；".join(entry.issues) if entry.issues else "正常"
            print(f"{entry.status:<6} {entry.name:<18} {vis_txt:<46} {qnt_txt:<46} {note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only batch audit for patient DICOM directories using tools/ct_input.py."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=_DEFAULT_IMAGES_DIR,
        help="Root directory containing patient DICOM subdirectories (default: data/images).",
    )
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=_DEFAULT_CASES_DIR,
        help="Directory containing case JSON files for matching check (default: data/cases).",
    )
    parser.add_argument(
        "--no-cases",
        action="store_true",
        help="Skip matching against data/cases/ JSON files.",
    )
    parser.add_argument(
        "--case",
        default=None,
        help="Audit only a single subdirectory name under --images-dir.",
    )
    parser.add_argument(
        "--only-issues",
        action="store_true",
        help="Only list WARN and ERROR entries in the summary table.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Optional path to export audit results as UTF-8-SIG CSV.",
    )
    args = parser.parse_args(argv)

    entries, missing_cases, unmatched_dirs = audit_dataset(
        args.images_dir,
        cases_dir=None if args.no_cases else args.cases_dir,
        only_case=args.case,
    )
    _print_report(entries, missing_cases, unmatched_dirs, only_issues=args.only_issues)
    if args.out_csv is not None:
        _write_csv(entries, args.out_csv)
        print(f"\n已导出 CSV: {args.out_csv}")
    return 1 if any(e.status == "ERROR" for e in entries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
