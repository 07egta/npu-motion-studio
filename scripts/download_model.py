from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "OpenVINO/LCM_Dreamshaper_v7-int8-ov"
FLUX_MODEL_ID = "OpenVINO/FLUX.2-klein-4B-int4-ov"
ALLOW_PATTERNS = (
    "README.md",
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "unet/*",
    "vae_decoder/*",
    "vae_encoder/*",
)
# Community OpenVINO conversion of Lightricks/LTX-Video, pinned to the tested commit.
VIDEO_MODEL_ID = "Nekodeus/ltx-video-openvino"
VIDEO_REVISION = "a15daae43b6d6c7ec8c564046f5d0179cb037be6"
VIDEO_PATTERNS = ("*.json", "*.xml", "*.bin", "README.md")
FLUX_PATTERNS = (*ALLOW_PATTERNS, "openvino_config.json", "transformer/*")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the optional NPU image model")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--flux", action="store_true", help="download FLUX.2 klein 4B")
    parser.add_argument("--video", action="store_true", help="download LTX-Video (about 7 GB)")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.video:
        path = snapshot_download(
            repo_id=VIDEO_MODEL_ID,
            revision=VIDEO_REVISION,
            local_dir=args.destination,
            allow_patterns=list(VIDEO_PATTERNS),
            max_workers=4,
        )
        print(f"モデル準備完了: {path}")
        return
    path = snapshot_download(
        repo_id=FLUX_MODEL_ID if args.flux else MODEL_ID,
        local_dir=args.destination,
        allow_patterns=list(FLUX_PATTERNS if args.flux else ALLOW_PATTERNS),
        max_workers=8,
    )
    print(f"モデル準備完了: {path}")


if __name__ == "__main__":
    main()
