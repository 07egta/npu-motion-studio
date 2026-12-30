from __future__ import annotations

import base64
import hashlib
import io
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from npu_motion_studio.domain import MotionArtifact, MotionRequest
from npu_motion_studio.dynamic_motion import frame_prompt, strength_for, warp_condition
from npu_motion_studio.engines.base import EngineProbe, MotionEngine, ProgressCallback
from npu_motion_studio.engines.ltx_video import LTXVideoGenerator, video_model_directory
from npu_motion_studio.engines.overlap_pipeline import OverlappedRifePipeline
from npu_motion_studio.engines.rife_vulkan import RifeVulkanInterpolator
from npu_motion_studio.engines.video_pipeline import (
    encode_mp4,
    interpolate_anchors,
    interpolate_preview,
)
from npu_motion_studio.flowcache.motion import route_motion
from npu_motion_studio.motion_brush import brush_warp, decode_brush_mask, enforce_lock
from npu_motion_studio.prompting import (
    ActionKind,
    LocalPromptTranslator,
    classify_action,
    compact_prompt,
)
from npu_motion_studio.scheduler import DeadlineScheduler

MODEL_ID = "OpenVINO/LCM_Dreamshaper_v7-int8-ov"
MODEL_FOLDER_NAME = "LCM_Dreamshaper_v7-int8-ov"
TRANSLATION_MODEL_FOLDER = "opus-mt-ja-en"
REQUIRED_MODEL_FILES = (
    "model_index.json",
    "text_encoder/openvino_model.xml",
    "unet/openvino_model.xml",
    "vae_decoder/openvino_model.xml",
    "vae_encoder/openvino_model.xml",
)


FLUX_FOLDER_NAME = "FLUX.2-klein-4B-int4-ov"
FLUX_MODEL_FILES = (
    "model_index.json",
    "text_encoder/openvino_model.bin",
    "transformer/openvino_model.bin",
    "vae_decoder/openvino_model.bin",
    "vae_encoder/openvino_model.bin",
    "tokenizer/openvino_tokenizer.bin",
)


def _is_flux(directory: Path) -> bool:
    index = directory / "model_index.json"
    return index.is_file() and "Flux2" in index.read_text(encoding="utf-8")


def _missing_files(directory: Path) -> list[str]:
    required = FLUX_MODEL_FILES if _is_flux(directory) else REQUIRED_MODEL_FILES
    return [name for name in required if not (directory / name).is_file()]


def _devices() -> tuple[str, str, str]:
    """Text encoder, denoiser and VAE devices; NMS_DEVICES overrides for benchmarking."""
    names = tuple(os.environ.get("NMS_DEVICES", "CPU,NPU,GPU").split(","))
    return names if len(names) == 3 else ("CPU", "NPU", "GPU")


def _default_runtime_root() -> Path:
    return Path(__file__).resolve().parents[3] / ".runtime"


def _model_directory() -> Path:
    configured = os.environ.get("NMS_MODEL_DIRECTORY")
    if configured:
        return Path(configured).expanduser()
    flux = _default_runtime_root() / "models" / FLUX_FOLDER_NAME
    wants_flux = os.environ.get("NMS_MODEL", "").lower() != "lcm"
    if wants_flux and _is_flux(flux) and not _missing_files(flux):
        return flux
    return _default_runtime_root() / "models" / MODEL_FOLDER_NAME


def _translation_directory() -> Path:
    configured = os.environ.get("NMS_TRANSLATION_MODEL_DIRECTORY")
    if configured:
        return Path(configured).expanduser()
    return _default_runtime_root() / "models" / TRANSLATION_MODEL_FOLDER


def _cache_directory() -> Path:
    configured = os.environ.get("NMS_COMPILE_CACHE_DIRECTORY")
    if configured:
        return Path(configured).expanduser()
    return _default_runtime_root() / "compile_cache"


@dataclass(frozen=True, slots=True)
class PreparedInput:
    canvas: Image.Image
    crop_box: tuple[int, int, int, int]
    output_size: tuple[int, int]


def _even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def _prepare_input_image(image: Image.Image) -> PreparedInput:
    source = ImageOps.exif_transpose(image).convert("RGB")
    width, height = source.size
    if width >= height:
        output_width = 512
        output_height = min(512, _even(512 * height / width))
    else:
        output_height = 512
        output_width = min(512, _even(512 * width / height))

    background = ImageOps.fit(source, (512, 512), Image.Resampling.LANCZOS).filter(
        ImageFilter.GaussianBlur(radius=24)
    )
    foreground = source.resize((output_width, output_height), Image.Resampling.LANCZOS)
    left = (512 - output_width) // 2
    top = (512 - output_height) // 2
    background.paste(foreground, (left, top))
    return PreparedInput(
        canvas=background,
        crop_box=(left, top, left + output_width, top + output_height),
        output_size=(output_width, output_height),
    )


def _load_data_url_image(value: str) -> Image.Image:
    try:
        header, encoded = value.split(",", 1)
        if ";base64" not in header:
            raise ValueError
        raw = base64.b64decode(encoded, validate=True)
        image = Image.open(io.BytesIO(raw))
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - malformed user image is normalized here
        raise ValueError("入力画像を読み込めませんでした") from exc


def _decode_data_url(value: str) -> PreparedInput:
    return _prepare_input_image(_load_data_url_image(value))


def _prepare_transition_target(value: str, start: PreparedInput) -> Image.Image:
    source = _load_data_url_image(value)
    output_width, output_height = start.output_size
    background = ImageOps.fit(
        source, (output_width, output_height), Image.Resampling.LANCZOS
    ).filter(ImageFilter.GaussianBlur(radius=18))
    foreground = ImageOps.contain(
        source, (output_width, output_height), Image.Resampling.LANCZOS
    )
    left = (output_width - foreground.width) // 2
    top = (output_height - foreground.height) // 2
    background.paste(foreground, (left, top))

    canvas = ImageOps.fit(background, (512, 512), Image.Resampling.LANCZOS).filter(
        ImageFilter.GaussianBlur(radius=24)
    )
    crop_left, crop_top, _, _ = start.crop_box
    canvas.paste(background, (crop_left, crop_top))
    return canvas


def _array(image: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))


def _cropped_array(image: Image.Image, crop_box: tuple[int, int, int, int]) -> np.ndarray:
    return _array(image.crop(crop_box))


def _seed(prompt: str, mode: str) -> int:
    digest = hashlib.blake2s(f"{prompt}:{mode}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _transition_prompt(
    base_prompt: str,
    action: ActionKind,
    index: int,
    count: int,
) -> str:
    phase = index / max(1, count - 1)
    if action == ActionKind.TRANSFORM:
        timed_action = compact_prompt(base_prompt, max_words=58)
    else:
        timed_action = compact_prompt(frame_prompt(base_prompt, action, index, count), max_words=52)
    if phase <= 0.18:
        form_cue = "starting form dominant, earliest destination traits visibly emerging"
    elif phase <= 0.42:
        form_cue = "origin visibly morphing into destination, both forms readable in one body"
    elif phase <= 0.64:
        form_cue = "coherent halfway hybrid, origin and destination features equally visible"
    elif phase <= 0.86:
        form_cue = "destination form dominant, only a few origin traits remain"
    else:
        form_cue = "destination form nearly complete, final origin traces disappearing"
    return (
        f"{timed_action}, {form_cue}, continuous physical metamorphosis, "
        "one coherent subject, single scene, stable background, "
        "no text, no captions, no split screen, no collage, no watermark"
    )


def _transition_strength(mode: str, phase: float) -> float:
    """Denoise strongly in the middle while protecting recognisable A/B forms near edges."""
    peak = {"fast": 0.62, "fun": 0.72, "wow": 0.78}[mode]
    edge = {"fast": 0.26, "fun": 0.28, "wow": 0.30}[mode]
    # A steep bell curve gives the NPU freedom to invent a coherent hybrid at
    # the centre, then rapidly hands control back to the real endpoint images.
    middle_weight = max(0.0, 4.0 * phase * (1.0 - phase)) ** 4
    return edge + (peak - edge) * middle_weight


def _glyph_frame_prompt(base_prompt: str, index: int, count: int) -> str:
    """Prompt the NPU to morph a character sheet without deleting its layout."""
    phase = 0.0 if count <= 1 else index / (count - 1)
    if phase < 0.25:
        stage = "the original printed characters are still clearly readable"
    elif phase < 0.58:
        stage = "each character is halfway through a fluid alien-symbol metamorphosis"
    elif phase < 0.86:
        stage = "the new expressive glyph shapes are dominant but each cell stays aligned"
    else:
        stage = "a finished set of distinct original glyphs fills the same character cells"
    return (
        f"{base_prompt}, {stage}, preserve the exact grid, spacing, cell count, "
        "and one symbol per cell, "
        "transform the ink naturally with organic strokes and luminous material, no extra objects, "
        "no split screen, no collage, no watermark"
    )


class OpenVINOLCMEngine(MotionEngine):
    key = "openvino-lcm"

    def __init__(self) -> None:
        self.model_directory = _model_directory()
        self.cache_directory = _cache_directory()
        self.translator = LocalPromptTranslator(_translation_directory())
        self.rife = RifeVulkanInterpolator()
        self.video = LTXVideoGenerator(
            video_model_directory(_default_runtime_root()), self.cache_directory
        )
        self._pipeline_lock = threading.RLock()
        self._image_pipeline = None
        self._text_pipeline = None
        self._fallback_note: str | None = None
        self._prepared = False

    @property
    def is_flux(self) -> bool:
        return _is_flux(self.model_directory)

    @property
    def model_label(self) -> str:
        return "FLUX.2 klein 4B" if self.is_flux else "LCM Dreamshaper v7"

    @property
    def ready(self) -> bool:
        return self._prepared

    def probe(self) -> EngineProbe:
        missing = _missing_files(self.model_directory)
        if missing:
            return EngineProbe(
                "NPU + Arc Dynamic Motion",
                False,
                "モデルが未準備です。setup_windows.batを実行してください",
                False,
            )
        try:
            import cv2  # noqa: F401
            import imageio_ffmpeg  # noqa: F401
            import openvino as ov
            import openvino_genai  # noqa: F401

            devices = tuple(ov.Core().available_devices)
        except (ImportError, RuntimeError, OSError) as exc:
            return EngineProbe("NPU + Arc Dynamic Motion", False, f"実行環境不足: {exc}", False)
        has_npu = any(str(device).upper().startswith("NPU") for device in devices)
        has_gpu = any(str(device).upper().startswith("GPU") for device in devices)
        detail = "NPU画像生成 + Arc GPU補間"
        if not self.rife.available:
            detail += "（GPU補間は準備中、CPU補間で起動）"
        return EngineProbe("NPU + Arc Dynamic Motion", has_npu and has_gpu, detail, has_npu)

    def prepare(self) -> None:
        self._ensure_pipelines()
        self._prepared = True
        self.translator.prepare()
        warmup_path = self.cache_directory / "video-encoder-warmup.mp4"
        blank = np.zeros((512, 512, 3), dtype=np.uint8)
        encode_mp4([blank, blank], warmup_path, fps=16)
        warmup_path.unlink(missing_ok=True)

    def _compile(self, pipeline_class: object) -> object:
        def build(properties: dict[str, object]) -> object:
            pipeline = pipeline_class(str(self.model_directory))
            pipeline.reshape(1, 512, 512, 1.0)
            pipeline.compile(*_devices(), **properties)
            return pipeline

        npu_cache = self.cache_directory / "npu"
        npu_cache.mkdir(parents=True, exist_ok=True)
        if not self.is_flux:
            return build(
                {
                    "config": {
                        "DEVICE_PROPERTIES": {
                            "CPU": {},
                            "NPU": {"CACHE_DIR": str(npu_cache)},
                            "GPU": {},
                        }
                    }
                }
            )
        # FLUX.2 adds its own NPU settings; only a plain compile cache is passed in.
        try:
            return build({"CACHE_DIR": str(npu_cache)})
        except RuntimeError:
            return build({})

    def _ensure_pipelines(self) -> tuple[object, object | None, float]:
        """Compile the image-to-image pipeline, falling back to LCM if FLUX cannot load."""
        with self._pipeline_lock:
            if self._image_pipeline is not None:
                return self._image_pipeline, self._text_pipeline, 0.0
            import openvino_genai as ov_genai

            started = time.perf_counter()
            try:
                image_pipeline = self._compile(ov_genai.Image2ImagePipeline)
            except (RuntimeError, MemoryError) as exc:
                fallback = self.model_directory.parent / MODEL_FOLDER_NAME
                if not self.is_flux or _missing_files(fallback):
                    raise
                reason = str(exc).strip().splitlines()[-1][:200] if str(exc).strip() else "memory"
                self._fallback_note = f"FLUX.2を読み込めないためLCMを使用: {reason}"
                self.model_directory = fallback
                image_pipeline = self._compile(ov_genai.Image2ImagePipeline)
            if not self.is_flux:
                self._text_pipeline = ov_genai.Text2ImagePipeline(image_pipeline)
            self._image_pipeline = image_pipeline
            return image_pipeline, self._text_pipeline, time.perf_counter() - started

    def _ensure_text_pipeline(self) -> object:
        # FLUX.2 on the NPU has static shapes that differ between the two modes, so the
        # text-to-image pipeline is compiled only when someone starts without an image.
        with self._pipeline_lock:
            if self._text_pipeline is None:
                import openvino_genai as ov_genai

                self._text_pipeline = self._compile(ov_genai.Text2ImagePipeline)
            return self._text_pipeline

    def _generate_video(
        self,
        request: MotionRequest,
        output_directory: Path,
        progress: ProgressCallback,
    ) -> MotionArtifact:
        progress("analysis", 3, "日本語と動作を理解しています")
        prompt = self.translator.translate(request.prompt, keywords=False) if request.prompt else ""
        image = None
        if request.input_image_data_url:
            prepared = _decode_data_url(request.input_image_data_url)
            image = prepared.canvas.crop(prepared.crop_box)
        with self._pipeline_lock:
            # The still-image models and the video model do not fit in memory together.
            self._image_pipeline = None
            self._text_pipeline = None
        artifact = self.video.generate(request, prompt, image, output_directory, progress)
        if prompt:
            return replace(artifact, notes=(*artifact.notes, f"日本語解釈: {prompt}"))
        return artifact

    def generate(
        self,
        request: MotionRequest,
        output_directory: Path,
        scheduler: DeadlineScheduler,
        progress: ProgressCallback,
    ) -> MotionArtifact:
        if request.creation_mode == "video":
            return self._generate_video(request, output_directory, progress)
        import openvino as ov

        # Free the video model before drawing still frames again.
        self.video.release()
        started = time.monotonic()
        is_transition = request.creation_mode == "transition"
        prompt_source = request.prompt or (
            "natural AI transformation of the printed characters into expressive alien glyphs"
            if request.glyph_mode
            else "smooth cinematic transformation from the first image to the second image"
        )
        route = route_motion(prompt_source)
        action = ActionKind.TRANSFORM if request.glyph_mode else classify_action(prompt_source)
        seed = _seed(request.prompt, request.mode)
        notes: list[str] = [
            f"NPU anchors / action={action.value} / route={route.kind.value}",
            (
                "AとBを固定し、途中だけをNPUで描画"
                if is_transition
                else (
                    "文字シートを元に、各文字の形をNPUで自然に変化"
                    if request.glyph_mode
                    else "元画像を残しながら時間別の指示でNPU再描画"
                )
            ),
        ]

        progress("analysis", 3, "日本語と動作を理解しています")
        translated_prompt = compact_prompt(self.translator.translate(prompt_source))
        if translated_prompt != request.prompt.strip():
            notes.append(f"日本語解釈: {translated_prompt}")

        progress("image", 7, "NPUとGPUを準備しています")
        image_pipeline, _, compile_seconds = self._ensure_pipelines()
        flux = self.is_flux
        notes.append(f"AIモデル: {self.model_label}")
        if self._fallback_note:
            notes.append(self._fallback_note)
        if compile_seconds:
            notes.append(f"モデル準備 {compile_seconds:.2f}秒")

        desired = request.anchor_count or {"fast": 4, "fun": 8, "wow": 12}[request.mode]
        fps = {"fast": 16, "fun": 24, "wow": 24}[request.mode]
        inference_steps = 4 if flux else {"fast": 4, "fun": 6, "wow": 8}[request.mode]
        has_input = bool(request.input_image_data_url)
        strength = strength_for(action, request.mode, has_input_image=has_input)
        crop_box = (0, 0, 512, 512)

        image_started = time.perf_counter()
        prepared: PreparedInput | None = None
        if request.input_image_data_url:
            prepared = _decode_data_url(request.input_image_data_url)
            base = prepared.canvas
            crop_box = prepared.crop_box
            notes.append(
                f"元画像を保持: {prepared.output_size[0]}x{prepared.output_size[1]} "
                "(変形・正方形クロップなし)"
            )
        else:
            progress("image", 10, "最初の絵をNPUで描いています")
            first_prompt = frame_prompt(translated_prompt, action, 0, desired)
            tensor = self._ensure_text_pipeline().generate(
                first_prompt,
                width=512,
                height=512,
                num_inference_steps=inference_steps,
                guidance_scale=1.0,
                rng_seed=seed,
            )
            base = Image.fromarray(tensor.data[0])

        move_mask = None
        lock_mask = None
        if prepared is not None:
            move_mask = decode_brush_mask(
                request.motion_mask_data_url,
                crop_box=prepared.crop_box,
                output_size=prepared.output_size,
            )
            lock_mask = decode_brush_mask(
                request.lock_mask_data_url,
                crop_box=prepared.crop_box,
                output_size=prepared.output_size,
            )
        if move_mask is not None or lock_mask is not None:
            notes.append(
                "Motion Brush: 赤=強く動かす / 青=固定"
                f" / 方向=({request.motion_vector_x:.2f}, {request.motion_vector_y:.2f})"
            )

        loop_enabled = request.seamless_loop and not is_transition
        total_frames = max(2, round(request.duration_seconds * fps))
        planned_pairs = desired if loop_enabled else desired - 1
        overlap = (
            OverlappedRifePipeline(
                self.rife,
                pair_count=planned_pairs,
                total_frames=total_frames,
                fps=fps,
            )
            if self.rife.available and desired >= 2 and not request.is_preview
            else None
        )
        parallel_note = "（GPUも同時処理）" if overlap is not None else ""

        def render_anchor(
            anchor: Image.Image,
            index: int,
            *,
            exact_endpoint: bool = False,
        ) -> np.ndarray:
            rendered = anchor
            if not exact_endpoint:
                # A→B frames already carry the change; warping them bends the background.
                if not is_transition:
                    rendered = warp_condition(rendered, action, index, desired)
                rendered = brush_warp(
                    rendered,
                    move_mask,
                    vector_x=request.motion_vector_x,
                    vector_y=request.motion_vector_y,
                    phase=index / max(1, desired - 1),
                    loop=loop_enabled,
                )
                rendered = enforce_lock(rendered, base, lock_mask)
            return _cropped_array(rendered, crop_box)

        anchors = [base]
        arrays = [render_anchor(base, 0, exact_endpoint=True)]

        def append_anchor(anchor: Image.Image, index: int, *, exact_endpoint: bool = False) -> None:
            anchors.append(anchor)
            rendered = render_anchor(anchor, index, exact_endpoint=exact_endpoint)
            if overlap is not None:
                overlap.submit(arrays[-1], rendered)
            arrays.append(rendered)

        if is_transition:
            if prepared is None or request.target_image_data_url is None:
                raise ValueError("AとBの画像を2枚とも選んでください")
            target = _prepare_transition_target(request.target_image_data_url, prepared)
            for index in range(1, desired - 1):
                estimated_finish = max(8.0, request.duration_seconds * 1.6)
                if not scheduler.can_start(4.0 + estimated_finish):
                    notes.append(f"安全上限のため中間画像を{len(anchors) - 1}枚で確定")
                    break
                phase = index / (desired - 1)
                eased = phase * phase * (3.0 - 2.0 * phase)
                # No whole-frame wave warp here: it bent the background in every
                # in-between frame. The blend alone guides the metamorphosis.
                condition = Image.blend(base, target, eased)
                condition = brush_warp(
                    condition,
                    move_mask,
                    vector_x=request.motion_vector_x,
                    vector_y=request.motion_vector_y,
                    phase=phase,
                    loop=False,
                )
                # FLUX.2 uses the frame as a reference image and has no strength setting.
                strength_args = (
                    {} if flux else {"strength": _transition_strength(request.mode, phase)}
                )
                progress(
                    "image",
                    12 + round(56 * index / max(1, desired - 1)),
                    f"NPUでA→Bの途中 {index}/{desired - 2}{parallel_note}",
                )
                tensor = image_pipeline.generate(
                    _transition_prompt(translated_prompt, action, index, desired),
                    ov.Tensor(_array(condition)[None]),
                    width=512,
                    height=512,
                    num_inference_steps=inference_steps,
                    **strength_args,
                    guidance_scale=1.0,
                    rng_seed=seed,
                )
                generated = enforce_lock(Image.fromarray(tensor.data[0]), base, lock_mask)
                append_anchor(generated, index)
            append_anchor(target, desired - 1, exact_endpoint=True)
            notes.append("端点固定: 先頭=A / 最終=B")
        else:
            evolving_actions = {"build", "transform", "flow"}
            while len(anchors) < desired:
                estimated_finish = max(8.0, request.duration_seconds * 1.6)
                if not scheduler.can_start(4.0 + estimated_finish):
                    notes.append(f"安全上限のためAIキーフレームを{len(anchors)}枚で確定")
                    break
                index = len(anchors)
                progress(
                    "image",
                    12 + round(56 * index / max(1, desired - 1)),
                    f"NPUで大きな動き {index + 1}/{desired}{parallel_note}",
                )
                source = anchors[-1] if action.value in evolving_actions else base
                condition = warp_condition(source, action, index, desired)
                condition = brush_warp(
                    condition,
                    move_mask,
                    vector_x=request.motion_vector_x,
                    vector_y=request.motion_vector_y,
                    phase=index / max(1, desired - 1),
                    loop=loop_enabled,
                )
                prompt = (
                    _glyph_frame_prompt(translated_prompt, index, desired)
                    if request.glyph_mode
                    else frame_prompt(translated_prompt, action, index, desired)
                )
                tensor = image_pipeline.generate(
                    prompt,
                    ov.Tensor(_array(condition)[None]),
                    width=512,
                    height=512,
                    num_inference_steps=inference_steps,
                    **({} if flux else {"strength": strength}),
                    guidance_scale=1.0,
                    rng_seed=seed,
                )
                generated = enforce_lock(Image.fromarray(tensor.data[0]), base, lock_mask)
                append_anchor(generated, index)
        image_seconds = time.perf_counter() - image_started

        interpolation_anchors = arrays
        if loop_enabled and len(arrays) >= 2:
            interpolation_anchors = [*arrays, arrays[0]]
            if overlap is not None:
                overlap.submit(arrays[-1], arrays[0])
            notes.append("シームレスループ: 最後から最初へGPUで補間")
        progress(
            "motion",
            72,
            (
                "NPUと同時に始めたGPU処理の残りを仕上げています"
                if overlap is not None
                else "高速プレビューをつないでいます"
            ),
        )
        interpolation_backend = "CPU bidirectional DIS"
        flow_seconds = 0.0
        overlap_wait_seconds = 0.0
        if request.is_preview:
            frames, interpolation_seconds = interpolate_preview(
                interpolation_anchors,
                duration_seconds=request.duration_seconds,
                fps=fps,
            )
            interpolation_backend = "Fast preview blend"
        elif overlap is not None and len(arrays) == desired:
            try:
                frames, interpolation_seconds, overlap_wait_seconds = overlap.finish()
                interpolation_backend = "Arc GPU RIFE Vulkan (NPU overlap)"
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                notes.append(f"GPU補間をCPUへ切替: {exc}")
                frames, flow_seconds, interpolation_seconds = interpolate_anchors(
                    interpolation_anchors,
                    duration_seconds=request.duration_seconds,
                    fps=fps,
                )
        else:
            if overlap is not None:
                overlap.close()
            frames, flow_seconds, interpolation_seconds = interpolate_anchors(
                interpolation_anchors,
                duration_seconds=request.duration_seconds,
                fps=fps,
            )
        if loop_enabled and len(frames) > 2:
            frames = frames[:-1]
            frames[-1] = arrays[0].copy()
        elif is_transition and len(frames) >= 2:
            frames[0] = arrays[0].copy()
            frames[-1] = arrays[-1].copy()

        progress("encode", 94, "滑らかなMP4に仕上げています")
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / f"{uuid.uuid4().hex}.mp4"
        encode_seconds, codec = encode_mp4(frames, output_path, fps=fps)
        elapsed = time.monotonic() - started
        notes.extend(
            (
                (
                    f"NPUで{max(0, len(anchors) - 2)}枚の途中を描き、"
                    f"AからBへ{len(frames)}コマでつなぎました"
                    if is_transition
                    else f"NPUで{len(anchors)}枚を描き、Arc GPUで{len(frames)}コマに"
                    f"つなぎました{'（Aへ戻る）' if loop_enabled else ''}"
                ),
                f"AI anchors={len(anchors)} / {fps}fps / {len(frames)} frames",
                f"NPU画像 {image_seconds:.2f}秒",
                f"{interpolation_backend} {flow_seconds + interpolation_seconds:.2f}秒",
                (
                    f"NPU終了後のGPU待ち {overlap_wait_seconds:.2f}秒"
                    if interpolation_backend.endswith("(NPU overlap)")
                    else (
                        "4枚プレビューは軽量補間、完成版はArc GPU RIFE"
                        if request.is_preview
                        else "直列フォールバックで処理"
                    )
                ),
                f"MP4 {encode_seconds:.2f}秒 ({codec})",
            )
        )
        progress("delivery", 100, "できました")
        return MotionArtifact(
            path=output_path,
            media_type="video/mp4",
            elapsed_seconds=elapsed,
            degraded=len(anchors) < desired or interpolation_backend.startswith("CPU"),
            notes=tuple(notes),
        )
