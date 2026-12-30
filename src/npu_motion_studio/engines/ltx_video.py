"""Real video generation (not keyframes + interpolation) with LTX-Video on OpenVINO."""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from npu_motion_studio.domain import MotionArtifact, MotionRequest
from npu_motion_studio.engines.base import ProgressCallback
from npu_motion_studio.engines.video_pipeline import encode_mp4

VIDEO_FOLDER_NAME = "LTX-Video-int8-ov"
VIDEO_MODEL_FILES = (
    "model_index.json",
    "text_encoder/openvino_model.bin",
    "transformer/openvino_model.bin",
    "vae_decoder/openvino_model.bin",
    "vae_encoder/openvino_model.bin",
    "tokenizer/openvino_tokenizer.bin",
)
FPS = 24
MAX_SECONDS = 5.0  # this model starts to dissolve subjects in longer clips
STEPS = {"fast": 20, "fun": 30, "wow": 40}
# (width, height) pairs, all multiples of 32.
SIZES = {
    "fast": ((640, 416), (512, 512), (416, 640)),
    "fun": ((704, 480), (576, 576), (480, 704)),
    "wow": ((768, 512), (640, 640), (512, 768)),
}
NEGATIVE_PROMPT = (
    "static, frozen, still photograph, no movement, morphing, melting, dissolving, "
    "low quality, blurry, distorted, deformed, extra limbs, text, watermark"
)


def video_model_directory(runtime_root: Path) -> Path:
    configured = os.environ.get("NMS_VIDEO_MODEL_DIRECTORY")
    if configured:
        return Path(configured).expanduser()
    return runtime_root / "models" / VIDEO_FOLDER_NAME


def missing_video_files(directory: Path) -> list[str]:
    return [name for name in VIDEO_MODEL_FILES if not (directory / name).is_file()]


def frame_count(duration_seconds: float) -> int:
    """LTX accepts 8n+1 frames."""
    seconds = min(MAX_SECONDS, duration_seconds)
    return 8 * max(1, round(seconds * FPS / 8)) + 1


def frame_size(mode: str, source_size: tuple[int, int] | None) -> tuple[int, int]:
    """Choose the landscape, square or portrait size closest to the input image."""
    sizes = SIZES[mode]
    if source_size is None:
        return sizes[0]
    ratio = source_size[0] / source_size[1]
    return min(sizes, key=lambda size: abs(np.log(size[0] / size[1] / ratio)))


def video_prompt(prompt: str) -> str:
    subject = prompt.strip().rstrip(".") or "The subject moves naturally"
    return (
        f"{subject}. The motion is smooth, continuous and clearly visible. "
        "The subject keeps the same shape, face and colors in every frame. "
        "Stable background, sharp details, realistic cinematic footage."
    )


class LTXVideoGenerator:
    def __init__(self, model_directory: Path, cache_directory: Path) -> None:
        self.model_directory = model_directory
        self.cache_directory = cache_directory
        self._pipelines: dict[bool, object] = {}
        self._device = ""
        self._lock = threading.RLock()

    def release(self) -> None:
        with self._lock:
            self._pipelines.clear()

    def _pipeline(self, with_image: bool) -> object:
        with self._lock:
            if with_image not in self._pipelines:
                import openvino_genai as ov_genai

                # Keep only one: each pipeline holds several gigabytes of weights.
                self._pipelines.clear()
                pipeline_class = (
                    ov_genai.Image2VideoPipeline if with_image else ov_genai.Text2VideoPipeline
                )
                device = os.environ.get("NMS_VIDEO_DEVICE", "GPU")
                cache = self.cache_directory / "video"
                cache.mkdir(parents=True, exist_ok=True)
                try:
                    pipeline = pipeline_class(
                        str(self.model_directory), device, CACHE_DIR=str(cache)
                    )
                except RuntimeError:
                    if device == "CPU":
                        raise
                    device = "CPU"
                    pipeline = pipeline_class(str(self.model_directory), device)
                self._device = device
                self._pipelines[with_image] = pipeline
            return self._pipelines[with_image]

    def generate(
        self,
        request: MotionRequest,
        prompt: str,
        image: Image.Image | None,
        output_directory: Path,
        progress: ProgressCallback,
    ) -> MotionArtifact:
        if missing_video_files(self.model_directory):
            raise RuntimeError(
                "AI動画モデルがありません。setup_windows.batをもう一度実行してください"
            )
        import openvino as ov
        import openvino_genai as ov_genai

        started = time.monotonic()
        width, height = frame_size(request.mode, image.size if image else None)
        frames_wanted = frame_count(request.duration_seconds)
        steps = STEPS[request.mode]
        progress("image", 8, "AI動画モデルを準備しています（初回は時間がかかります）")
        pipeline = self._pipeline(image is not None)
        stopped: list[BaseException] = []

        def on_step(step: int, total: int, _latent: object) -> bool:
            try:
                progress(
                    "image",
                    10 + round(80 * (step + 1) / total),
                    f"AIが動画を描いています {step + 1}/{total}",
                )
            except BaseException as exc:  # cancelled: stop cleanly, re-raise outside C++
                stopped.append(exc)
                return True
            return False

        options = {
            "negative_prompt": NEGATIVE_PROMPT,
            "width": width,
            "height": height,
            "num_frames": frames_wanted,
            "num_inference_steps": steps,
            "guidance_scale": 3.0,
            "frame_rate": float(FPS),
            "generator": ov_genai.CppStdGenerator(int.from_bytes(os.urandom(4), "little")),
            "callback": on_step,
        }
        if image is None:
            result = pipeline.generate(video_prompt(prompt), **options)
        else:
            fitted = ImageOps.fit(
                image.convert("RGB"), (width, height), Image.Resampling.LANCZOS
            )
            result = pipeline.generate(
                ov.Tensor(np.asarray(fitted, dtype=np.uint8)), video_prompt(prompt), **options
            )
        if stopped:
            raise stopped[0]

        progress("encode", 94, "MP4に仕上げています")
        frames = [np.ascontiguousarray(frame) for frame in result.video.data[0]]
        output_directory.mkdir(parents=True, exist_ok=True)
        path = output_directory / f"{uuid.uuid4().hex}.mp4"
        _, codec = encode_mp4(frames, path, fps=FPS)
        notes = [
            "AIモデル: LTX-Video（本物の動画生成）",
            f"{width}x{height} / {len(frames)}コマ / {FPS}fps / {steps}ステップ / {self._device}",
            f"MP4: {codec}",
        ]
        if request.duration_seconds > MAX_SECONDS:
            notes.append("AI動画は崩れにくいように5秒までにしています")
        progress("delivery", 100, "できました")
        return MotionArtifact(
            path=path,
            media_type="video/mp4",
            elapsed_seconds=time.monotonic() - started,
            degraded=False,
            notes=tuple(notes),
        )
