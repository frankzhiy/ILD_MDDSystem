from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re
from subprocess import run
from tempfile import TemporaryDirectory

from dcm2niix import bin_path
from mlx_lm import generate, load
from mlx_reason_ct import load_model
from mlx_reason_ct.errors import InvalidInputError, ModelExecutionError
from nibabel import load as load_nifti
from numpy import cross
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue


ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "images"
MODELS = ROOT / "models"
READING_SKILL = Path(__file__).resolve().parent / "skills" / "hrct-observation" / "SKILL.md"
DICOM_TAGS = [
    "Modality", "SeriesInstanceUID", "WindowCenter", "WindowWidth",
    "ImageType", "ImageOrientationPatient", "SliceThickness", "NumberOfFrames",
    "PatientID", "IssuerOfPatientID", "PatientName", "StudyInstanceUID", "StudyDate",
    "ConvolutionKernel",
]
CHINESE_TERMS = {
    "mediastinum and hila": "纵隔及肺门",
    "interlobular septal thickening": "小叶间隔增厚",
    "traction bronchiectasis": "牵拉性支气管扩张",
    "ground-glass": "磨玻璃",
    "honeycombing": "蜂窝",
}
READING_TERMS = {
    "磨玻璃影": "ground-glass opacity", "实变": "consolidation",
    "网格影": "reticulation", "网格": "reticulation",
    "小叶内线": "intralobular lines", "小叶间隔": "interlobular septa",
    "叶间裂": "interlobar fissures", "支气管血管束": "bronchovascular bundles",
    "蜂窝": "honeycombing", "小叶中心型": "centrilobular type",
    "间隔旁型": "paraseptal type", "全小叶型": "panlobular type",
    "小叶中心": "centrilobular", "沿淋巴管": "perilymphatic",
    "树芽状": "tree-in-bud", "结构扭曲": "architectural distortion",
    "相对保留": "relative sparing", "征象": "imaging finding",
    "伴随关系": "relationships between associated findings",
    "整体均匀分布": "uniform distribution throughout the lungs",
    "牵拉性支气管或细支气管扩张": "traction bronchiectasis or bronchiolectasis",
    "聚拢": "crowding", "积气": "air accumulation", "积液": "fluid accumulation",
    "侧别": "laterality", "肺门与纵隔": "hila and mediastinum",
    "描述把握程度": "confidence in the observation",
    "考虑为某影像征象": "a possible imaging finding",
    "支气管血管束周围增厚": "peribronchovascular thickening",
    "支气管血管束周围": "peribronchovascular",
    "粗细": "coarseness", "疏密": "spacing", "走行": "course",
    "骨质改变": "osseous changes",
}


@dataclass
class CTSeries:
    label: str
    thickness: str
    patient_key: tuple[str, str]
    patient_name: str
    study_uid: str
    study_date: str
    kernel: str = ""
    paths: list[Path] = field(default_factory=list)
    frames: int = 0


def plane_name(orientation: tuple[float, ...]) -> str:
    if len(orientation) != 6:
        return "方向未标注"
    normal = abs(cross(orientation[:3], orientation[3:]))
    axis = normal.argmax()
    return ("矢状位", "冠状位", "轴位")[axis] if normal[axis] >= 0.97 else "斜位"


def display_window(center, width) -> str:
    # DICOM stores alternative window presets in paired order; show the first.
    if isinstance(center, MultiValue):
        center = next(iter(center), None)
    if isinstance(width, MultiValue):
        width = next(iter(width), None)
    if center in (None, "") or not width:
        return ""
    if -800 <= center <= -400 and 1000 <= width <= 2000:
        return "肺窗"
    if 0 <= center <= 100 and 200 <= width <= 500:
        return "软组织窗"
    return ""


def scan_series() -> list[CTSeries]:
    stacks = {}
    for path in sorted(IMAGES.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            tags = dcmread(path, stop_before_pixels=True, specific_tags=DICOM_TAGS)
        except InvalidDicomError:
            continue
        study_uid = tags.get("StudyInstanceUID")
        if tags.get("Modality") != "CT" or not study_uid or not tags.get("SeriesInstanceUID"):
            continue
        image_type = tags.get("ImageType", [])
        if {"LOCALIZER", "SCOUT"}.intersection(image_type):
            continue

        # A reformat series can also contain a reference image in a different plane.
        orientation = tuple(round(float(value), 4) for value in tags.get("ImageOrientationPatient", []))
        key = (study_uid, tags.SeriesInstanceUID, orientation)
        if key not in stacks:
            plane = plane_name(orientation)
            if {"MPR", "REFORMATTED"}.intersection(image_type):
                plane += "重建"
            window = display_window(tags.get("WindowCenter"), tags.get("WindowWidth"))
            thickness = tags.get("SliceThickness")
            patient_id = str(tags.get("PatientID") or "")
            issuer = str(tags.get("IssuerOfPatientID") or "")
            patient_name = str(tags.get("PatientName") or "").replace("^", " ").strip()
            study_date = str(tags.get("StudyDate") or "")
            stacks[key] = CTSeries(
                label=f"{plane} · {window}" if window else plane,
                thickness=f"{float(thickness):g}" if thickness else "",
                patient_key=(patient_id, issuer if patient_id else study_uid),
                patient_name=patient_name or "姓名未填写",
                study_uid=study_uid,
                study_date=f"{study_date[:4]}-{study_date[4:6]}-{study_date[6:]}" if study_date else "日期未填写",
                kernel=str(tags.get("ConvolutionKernel") or ""),
            )
        series = stacks[key]
        series.paths.append(path)
        series.frames += int(tags.get("NumberOfFrames") or 1)
    return [series for series in stacks.values() if series.frames > 1]


def choose_index(prompt: str, count: int) -> int:
    while True:
        choice = input(prompt).strip()
        if choice.isdecimal() and 1 <= int(choice) <= count:
            return int(choice) - 1
        print(f"请输入 1 到 {count} 之间的编号。")


def select_study(series_list: list[CTSeries]) -> list[CTSeries]:
    if not series_list:
        raise ValueError(f"没有在 {IMAGES} 中找到可用的 CT 序列。")

    by_patient = {}
    for series in series_list:
        by_patient.setdefault(series.patient_key, {}).setdefault(series.study_uid, []).append(series)

    patients = [list(studies.values()) for studies in by_patient.values()]
    for index, studies in enumerate(patients, 1):
        print(f"{index}. {studies[0][0].patient_name} · {len(studies)} 次检查")
    studies = patients[choose_index("\n输入患者编号 > ", len(patients))]

    if len(studies) > 1:
        for index, study in enumerate(studies, 1):
            print(f"{index}. {study[0].study_date} · {len(study)} 套 CT 序列")
        study = studies[choose_index("\n输入检查编号 > ", len(studies))]
    else:
        study = studies[0]

    print(f"\n检查日期 {study[0].study_date} · {len(study)} 套胸部 CT")
    return study


def select_series(series_list: list[CTSeries]) -> CTSeries:
    # The model consumes a 3D volume and reorients it internally. Prefer the
    # source axial stack, then thin slices and a lung reconstruction kernel.
    def priority(series):
        return (
            "轴位" in series.label and "重建" not in series.label,
            -float(series.thickness or "inf"),
            bool(re.search(r"LUNG|SHARP|BONE", series.kernel, re.I)),
            "肺窗" in series.label,
            series.frames,
        )

    return max(series_list, key=priority)


def convert_series(series: CTSeries, directory: Path) -> Path:
    dicom_dir = directory / "dicom"
    dicom_dir.mkdir()
    for index, path in enumerate(series.paths):
        (dicom_dir / f"{index:06}.dcm").symlink_to(path)

    result = run(
        [bin_path, "-g", "i", "-b", "n", "-z", "y", "-f", "scan", "-o", directory, dicom_dir],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError("DICOM 转换失败，请检查所选序列是否完整。")

    volumes = []
    for volume in directory.glob("*.nii.gz"):
        shape = load_nifti(volume).shape
        if len(shape) == 3 and min(shape) > 1:
            volumes.append(volume)
    if len(volumes) == 1:
        return volumes[0]
    # dcm2niix may write both the original stack and a geometry-corrected copy.
    corrected = [volume for volume in volumes if volume.name.startswith(("scan_Eq", "scan_Tilt"))]
    if len(volumes) == 2 and directory / "scan.nii.gz" in volumes and len(corrected) == 1:
        return corrected[0]
    raise ValueError("所选序列未转换出一份独立的三维 CT，请选择另一套序列。")


def translate(text, language, model, tokenizer):
    instruction = f"将以下文本翻译为{language}，只输出译文，不要额外解释：\n\n{text}"
    if "CTTERM" in text and language == "英语":
        instruction = "原文中每个 CTTERM 加数字的占位符都必须逐字保留一次。\n" + instruction
    if language == "简体中文":
        terms = [f"{english} 翻译成 {chinese}" for english, chinese in CHINESE_TERMS.items()
                 if english in text.lower()]
        if terms:
            instruction = "术语对应：\n" + "\n".join(terms) + "\n\n" + instruction
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], add_generation_prompt=True,
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=4096).strip()


def translate_reading(text, model, tokenizer):
    terms = []

    def protect(match):
        marker = f"CTTERM{len(terms):03d}"
        terms.append((marker, READING_TERMS[match.group()]))
        return f" {marker} "

    pattern = "|".join(re.escape(term) for term in sorted(READING_TERMS, key=len, reverse=True))
    protected = re.sub(pattern, protect, text)
    translated = translate(protected, "英语", model, tokenizer)
    if any(translated.count(marker) != 1 for marker, _ in terms):
        lines = []
        for line in protected.splitlines():
            if not line.strip():
                lines.append("")
                continue
            result = translate(line, "英语", model, tokenizer)
            markers = re.findall(r"CTTERM\d+", line)
            if any(result.count(marker) != 1 for marker in markers):
                parts = re.split(r"(CTTERM\d+)", line)
                result = " ".join(
                    part if part in markers else translate(part.strip(), "英语", model, tokenizer)
                    for part in parts if part.strip()
                )
            lines.append(result)
        translated = "\n".join(lines)
    for marker, term in terms:
        if translated.count(marker) != 1:
            raise ValueError("阅片规范翻译时关键术语未完整保留，请重新运行。")
        translated = translated.replace(marker, term)
    return translated


def report_prompts(model, tokenizer):
    skill = READING_SKILL.read_text(encoding="utf-8")
    body = skill.split("---", 2)[2].strip()
    common, *sections = re.split(r"(?m)^## ", body)
    instruction = translate_reading(common.strip(), model, tokenizer)
    instruction += "\n\nWrite the requested findings in English."
    prompts = []
    for section in sections:
        heading = section.split("\n", 1)[0]
        prompts.append((heading.strip(), translate_reading(section.strip(), model, tokenizer)))
    return instruction, prompts


def main():
    print("饭，今天要看哪位患者的胸部 CT？")
    study = select_study(scan_series())
    series = select_series(study)
    thickness = f"，层厚 {series.thickness} mm" if series.thickness else ""
    print(f"\n自动读取 {series.label} · {series.frames} 层{thickness}，生成中文报告……", flush=True)

    with TemporaryDirectory(prefix="ct-reading-") as scratch:
        scratch = Path(scratch)
        volume = convert_series(series, scratch)
        model, tokenizer = load(MODELS / "HY-MT1.5-1.8B-4bit")
        instruction, prompts = report_prompts(model, tokenizer)
        with load_model(
            image_path=volume, weights_path=MODELS / "MLX-Reason-CT", anatomy_region="chest",
        ) as session:
            observations = []
            sections = []
            for index, (heading, task) in enumerate(prompts, 1):
                print(f"正在观察：{heading}（{index}/{len(prompts)}）……", flush=True)
                report = session.run(
                    prompt=task + "\n\n" + instruction, max_new_tokens=2048,
                    output_dir=scratch / f"report-{index}",
                )["details"]["report"]
                observations.append(f"{heading}:\n{report}")
                chinese = translate(report, "简体中文", model, tokenizer)
                sections.append(f"{heading}：\n{chinese}")
            report_zh = "\n\n".join(sections)
            context = instruction + "\n\n" + "\n\n".join(task for _, task in prompts)
            history = [(context, "\n\n".join(observations))]
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            report_path = ROOT / "outputs" / "ct_reader" / stamp / "report.txt"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(report_zh + "\n", encoding="utf-8")
            print(f"\n胸部 CT 报告\n\n{report_zh}\n\n报告已保存到 {report_path}", flush=True)

            print("\n可以用中文追问这套 CT 或报告细节。输入 /退出 结束。")
            while True:
                question = input("\n饭 > ").strip()
                if question == "/退出":
                    return
                if not question:
                    continue
                prompt = translate(question, "英语", model, tokenizer)
                try:
                    answer = session.run(
                        prompt=prompt, history=history, output_dir=scratch / "chat", overwrite=True,
                    )["details"]["report"]
                except ModelExecutionError:
                    print("这次回答未能完整生成，请换个更简短的问题再试。")
                    continue
                history.append((prompt, answer))
                print(f"\n阅片助手 > {translate(answer, '简体中文', model, tokenizer)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n饭，本次阅片已结束。")
    except (ValueError, InvalidInputError, ModelExecutionError) as error:
        raise SystemExit(f"饭，阅片未完成。{error}") from None
