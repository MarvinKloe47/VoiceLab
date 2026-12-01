"""Explicit online setup for the pinned 0.6B Base checkpoint and its integrated tokenizer."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from voicelab.qwen import MODEL_ID, REVISION, model_inventory
from voicelab.storage import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Offizielles Qwen-Modell für lokale Inferenz bereitstellen")
    parser.add_argument("--output", type=Path, default=Path("models/qwen3-tts-0.6b"))
    args = parser.parse_args()
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=args.output,
                      allow_patterns=["*.json", "*.txt", "*.safetensors", "README.md", "LICENSE*"])
    write_json(args.output / "voicelab-model.json",
               {"repo": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
                "files": model_inventory(args.output)})


if __name__ == "__main__":
    main()

