"""Explicit online provisioning. The Voice Lab processing commands use local files."""

import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download, snapshot_download

from voicelab.config import Settings
from voicelab.storage import digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/lab.yaml"))
    parser.add_argument("--whisper-repo", default="Systran/faster-whisper-small")
    parser.add_argument("--revision", help="Optionale Hugging-Face-Commit-ID")
    parser.add_argument("--mms-dir", type=Path, help="Optionales Ziel für den deutschen MMS-Checkpoint")
    args = parser.parse_args()
    settings = Settings.load(args.config)
    snapshot_download(args.whisper_repo, revision=args.revision, local_dir=settings.whisper_model,
                      allow_patterns=["model.bin", "config.json", "tokenizer.json",
                                      "preprocessor_config.json", "vocabulary.*", "README.md"])
    if settings.segmentation_model:
        destination = Path(settings.segmentation_model)
        with tempfile.TemporaryDirectory() as temp:
            model = hf_hub_download("onnx-community/pyannote-segmentation-3.0", "onnx/model.onnx",
                                    revision="ba90199", local_dir=temp)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model, destination)
    if settings.event_model:
        destination = Path(settings.event_model)
        snapshot_download("audiomagic/yamnet-onnx", revision="f25b741", local_dir=destination.parent,
                          allow_patterns=["yamnet.onnx", "yamnet_class_map.csv", "LICENSE*"])
        if destination.name != "yamnet.onnx":
            shutil.copyfile(destination.with_name("yamnet.onnx"), destination)
    if args.mms_dir:
        snapshot_download("facebook/mms-tts-deu", revision="5cbe521", local_dir=args.mms_dir, allow_patterns=[
            "model.safetensors", "config.json", "tokenizer_config.json", "vocab.json",
            "special_tokens_map.json", "README.md",
        ])
    if not settings.separate:
        return
    if settings.demucs_model != "htdemucs":
        parser.error("Für andere Demucs-Modelle bitte das lokale Repository selbst bereitstellen.")
    root = Path(settings.demucs_repo)
    root.mkdir(parents=True, exist_ok=True)
    name = "955717e8-8726e21a.th"
    expected = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
    target = root / name
    if not target.is_file() or digest(target) != expected:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            partial = Path(tmp) / name
            urlretrieve("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + name, partial)
            if digest(partial) != expected:
                raise RuntimeError("Die Demucs-Prüfsumme stimmt nicht.")
            shutil.move(str(partial), target)
    (root / "htdemucs.yaml").write_text("models: ['955717e8']\n", encoding="utf-8")


if __name__ == "__main__":
    main()

