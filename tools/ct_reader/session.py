"""单套 3D CT 视觉会话封装（懒加载权重、KV 前缀复用与磁盘缓存）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, TypeVar

from configs.ct_reader_config import CTReaderConfig, load_ct_reader_config
from tools.ct_reader.cache import (
    CTObservationRecord,
    ObservationKind,
    build_cache_key,
    read_cached_observation,
    write_cached_observation,
)
from tools.ct_reader.dicom import (
    CTSeriesInfo,
    CTSeriesStack,
    compute_image_fingerprint,
    convert_series_to_nifti,
    group_studies,
    scan_series,
    select_best_series,
)

_PROMPT_PATH = Path(__file__).resolve().parent / "prompt.md"
_ANSWER_TAG_RE = re.compile(r"\s*<answer>.*?</answer>\s*$", re.IGNORECASE | re.DOTALL)
_T = TypeVar("_T")


def load_overview_prompt() -> str:
    """读取基线全胸视觉观察的英文提示词。"""
    text = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"CT baseline prompt is empty: {_PROMPT_PATH}")
    return text


def _is_nifti_path(path: Path) -> bool:
    return path.name.endswith((".nii", ".nii.gz"))


def _strip_answer_tag(text: str) -> str:
    return _ANSWER_TAG_RE.sub("", text).strip()


class CTReadSession:
    """单套 3D CT 的视觉感知会话（支持基线全胸观察与聚焦英文追问）。"""

    def __init__(
        self,
        image_path: str | Path | None = None,
        *,
        series_stack: CTSeriesStack | None = None,
        config: CTReaderConfig | None = None,
        use_cache: bool = True,
    ) -> None:
        if (image_path is None) == (series_stack is None):
            raise ValueError("必须且只能提供 image_path 或 series_stack 之一")

        self._config = config if config is not None else load_ct_reader_config()
        self._use_cache = use_cache
        self._stack: CTSeriesStack | None = None
        self._nifti_source: Path | None = None

        if series_stack is not None:
            self._stack = series_stack
            self._series_info = series_stack.info
            self._fingerprint = compute_image_fingerprint(
                Path(series_stack.info.source_path or "."),
                series_stack,
            )
        else:
            assert image_path is not None
            resolved = Path(image_path).expanduser().resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"CT 影像路径不存在: {resolved}")
            if resolved.is_file():
                if not _is_nifti_path(resolved):
                    raise ValueError(f"不支持的影像文件格式（仅支持 DICOM 目录或 .nii/.nii.gz）: {resolved}")
                self._nifti_source = resolved
                self._series_info = CTSeriesInfo(
                    label="NIfTI 3D",
                    thickness="",
                    patient_key=("", str(resolved)),
                    patient_name="",
                    study_uid="",
                    study_date="",
                    source_path=str(resolved),
                )
                self._fingerprint = compute_image_fingerprint(resolved, None)
            else:
                stacks = scan_series(resolved)
                studies = group_studies(stacks)
                if not studies:
                    raise ValueError(f"未在目录中找到可用的 3D CT 序列: {resolved}")
                if len(studies) > 1:
                    raise ValueError(
                        f"目录 {resolved} 中包含 {len(studies)} 次检查，请指定单次检查目录或传入选定序列"
                    )
                selected = select_best_series(studies[0].series)
                self._stack = selected
                self._series_info = selected.info
                self._fingerprint = compute_image_fingerprint(resolved, selected)

        self._observations: list[CTObservationRecord] = []
        self._scratch: TemporaryDirectory[str] | None = None
        self._backend: Any = None
        self._executor: ThreadPoolExecutor | None = None
        self._call_index = 0
        self._closed = False
        self._lock = Lock()

    @property
    def series_info(self) -> CTSeriesInfo:
        """返回当前会话选定的 CT 序列元数据。"""
        return self._series_info

    @property
    def observations(self) -> list[CTObservationRecord]:
        """返回本会话已产生的所有 CT 观察记录列表副本。"""
        with self._lock:
            return list(self._observations)

    @property
    def config(self) -> CTReaderConfig:
        """返回当前会话使用的 CTReaderConfig。"""
        return self._config

    def _run_on_mlx_thread(self, fn: Callable[[], _T]) -> _T:
        # MLX Metal streams are thread-bound; keep all backend calls on one worker thread.
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ct-reader-mlx",
            )
        return self._executor.submit(fn).result()

    def _ensure_backend_on_worker(self) -> Any:
        if self._backend is not None:
            return self._backend

        from mlx_reason_ct import load_model

        self._scratch = TemporaryDirectory(prefix="ct-reader-")
        scratch_path = Path(self._scratch.name)
        if self._nifti_source is not None:
            volume_path = self._nifti_source
        else:
            assert self._stack is not None
            volume_path = convert_series_to_nifti(self._stack, scratch_path)

        self._backend = load_model(
            image_path=volume_path,
            weights_path=self._config.weights_path,
            anatomy_region=self._config.anatomy_region,
            precision=self._config.precision,
            cache_chunk_size=self._config.cache_chunk_size,
            prefill_reuse=self._config.prefill_reuse,
        )
        return self._backend

    def _execute(
        self,
        *,
        kind: ObservationKind,
        prompt: str,
        max_new_tokens: int,
        history: Sequence[tuple[str, str]] | None,
    ) -> CTObservationRecord:
        with self._lock:
            if self._closed:
                raise RuntimeError("CTReadSession 已关闭")

            clean_prompt = prompt.strip()
            if not clean_prompt:
                raise ValueError("CT 观察或追问提示词不能为空")

            cache_dir = self._config.cache_dir
            cache_key: str | None = None
            if self._use_cache and cache_dir is not None and not history:
                cache_key = build_cache_key(
                    self._fingerprint,
                    kind,
                    clean_prompt,
                    self._config,
                    max_new_tokens=max_new_tokens,
                )
                cached_payload = read_cached_observation(cache_dir, cache_key)
                if cached_payload is not None:
                    obs_id = f"CT{len(self._observations) + 1}"
                    record = CTObservationRecord(
                        obs_id=obs_id,
                        kind=kind,
                        prompt=clean_prompt,
                        text=str(cached_payload["text"]),
                        cached=True,
                        elapsed_s=cached_payload.get("elapsed_s"),
                        ct_geometry=cached_payload.get("ct_geometry"),
                    )
                    self._observations.append(record)
                    return record

            def _run_call() -> dict[str, Any]:
                backend = self._ensure_backend_on_worker()
                assert self._scratch is not None
                self._call_index += 1
                output_dir = Path(self._scratch.name) / f"call-{self._call_index}"
                return backend.run(
                    prompt=clean_prompt,
                    history=history,
                    enable_thinking=self._config.enable_thinking,
                    max_new_tokens=max_new_tokens,
                    output_dir=output_dir,
                    overwrite=True,
                )

            result = self._run_on_mlx_thread(_run_call)
            details = result.get("details", {})
            report_text = _strip_answer_tag(str(details.get("report", "")))
            if not report_text:
                raise RuntimeError("NV-Reason-CT 未返回有效观察正文")

            generation = details.get("generation")
            elapsed_s = (
                float(generation["elapsed_s"])
                if isinstance(generation, dict) and generation.get("elapsed_s") is not None
                else None
            )
            ct_geometry = (
                dict(details["ct_geometry"])
                if isinstance(details.get("ct_geometry"), dict)
                else None
            )

            if cache_key is not None and cache_dir is not None:
                write_cached_observation(
                    cache_dir,
                    cache_key,
                    {
                        "fingerprint": self._fingerprint,
                        "kind": kind,
                        "prompt": clean_prompt,
                        "text": report_text,
                        "elapsed_s": elapsed_s,
                        "ct_geometry": ct_geometry,
                        "series": self._series_info.model_dump(),
                    },
                )

            obs_id = f"CT{len(self._observations) + 1}"
            record = CTObservationRecord(
                obs_id=obs_id,
                kind=kind,
                prompt=clean_prompt,
                text=report_text,
                cached=False,
                elapsed_s=elapsed_s,
                ct_geometry=ct_geometry,
            )
            self._observations.append(record)
            return record

    def read_overview(self, *, prompt: str | None = None) -> CTObservationRecord:
        """执行单次全胸基线观察，产出英文 raw_ct_observation。"""
        active_prompt = prompt if prompt is not None else load_overview_prompt()
        return self._execute(
            kind="overview",
            prompt=active_prompt,
            max_new_tokens=self._config.overview_max_new_tokens,
            history=None,
        )

    def ask(
        self,
        question: str,
        *,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> CTObservationRecord:
        """针对当前 3D CT 发起聚焦英文客观征象追问。"""
        return self._execute(
            kind="probe",
            prompt=question,
            max_new_tokens=self._config.probe_max_new_tokens,
            history=history,
        )

    def close(self) -> None:
        """释放底层 MLX 会话与临时目录。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._backend is not None and self._executor is not None:
                    backend = self._backend
                    self._executor.submit(backend.close).result()
                elif self._backend is not None:
                    self._backend.close()
            finally:
                self._backend = None
                if self._executor is not None:
                    self._executor.shutdown(wait=True)
                    self._executor = None
                if self._scratch is not None:
                    self._scratch.cleanup()
                    self._scratch = None

    def __enter__(self) -> CTReadSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
