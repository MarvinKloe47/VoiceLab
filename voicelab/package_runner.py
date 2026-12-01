"""Portable, standard-library entry point copied into each Piper training package."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else legacy_hash(stream)


def legacy_hash(stream) -> str:
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def verify(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unbekannte Trainingspaket-Version.")
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != expected:
            raise ValueError(f"Prüfsumme oder Pfad ungültig: {name}")
    return manifest


def command(root: Path, manifest: dict) -> list[str]:
    run = root / "run"
    return [
        sys.executable, "-m", "piper.train", "fit",
        "--seed_everything", str(manifest["seed"]),
        "--data.voice_name", manifest["speaker"],
        "--data.csv_path", str(root / "train" / "metadata.csv"),
        "--data.audio_dir", str(root / "train" / "wav"),
        "--data.espeak_voice", "de", "--model.sample_rate", "22050",
        "--data.batch_size", str(manifest["batch_size"]),
        "--trainer.max_epochs", str(manifest["epochs"]),
        "--trainer.accelerator", "gpu", "--trainer.devices", "1",
        "--trainer.deterministic", "true", "--model.mos_metric", "none",
        "--data.cache_dir", str(run / "cache"),
        "--data.config_path", str(run / "voice.json"),
        "--trainer.default_root_dir", str(run),
        "--model.warmstart_ckpt", str(root / "base.ckpt"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Piper-Paket prüfen oder gezielt starten")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="Paket, Paket-Lock und CUDA prüfen")
    mode.add_argument("--train", action="store_true", help="Nach erfolgreicher Prüfung GPU-Training starten")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    try:
        manifest = verify(root)
        print("Paketdateien verifiziert.")
        if args.gpu or args.train:
            installed = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"],
                                                encoding="utf-8")
            expected = (root / "requirements.lock").read_text(encoding="utf-8")
            if set(installed.splitlines()) != set(expected.splitlines()):
                raise ValueError("Die Trainingsumgebung weicht vom Paket-Lock ab.")
            subprocess.run([sys.executable, "-c",
                            "import torch; print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda'))"],
                           check=True)
        if args.train:
            (root / "run").mkdir(exist_ok=True)
            env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED=str(manifest["seed"]))
            subprocess.run(command(root, manifest), check=True, env=env)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

