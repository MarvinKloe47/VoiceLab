"""Versioned Piper workflow and a replaceable synthesis interface."""

import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .audio import measurements, read_wave, write_wave
from .backends import SpeechBackend
from .storage import digest, fingerprint, read_json, staging, write_json


class Synthesizer(Protocol):
    def synthesize(self, text: str, output: Path) -> None: ...


@dataclass(frozen=True)
class Piper:
    python: Path
    model: Path

    def synthesize(self, text: str, output: Path) -> None:
        if not text.strip():
            raise ValueError("Der Synthesetext ist leer.")
        subprocess.run([str(self.python), "-X", "utf8", "-m", "piper", "-m", str(self.model),
                        "-f", str(output)], input=text.encode("utf-8"), check=True)


@dataclass(frozen=True)
class MMS:
    model: Path

    @cached_property
    def loaded(self):
        from transformers import VitsModel, VitsTokenizer

        return (VitsTokenizer.from_pretrained(self.model, local_files_only=True),
                VitsModel.from_pretrained(self.model, local_files_only=True).eval())

    def synthesize(self, text: str, output: Path) -> None:
        import torch

        tokenizer, model = self.loaded
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            signal = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
        write_wave(output, np.rint(np.clip(signal, -1, 1) * 32767), model.config.sampling_rate)


@dataclass(frozen=True)
class Espeak:
    executable: Path

    def synthesize(self, text: str, output: Path) -> None:
        args = [str(self.executable)]
        if (self.executable.parent / "espeak-ng-data").is_dir():
            args.append(f"--path={self.executable.parent}")
        subprocess.run([*args, "-v", "de", "-b", "1", "-w", str(output), "--stdin"],
                       input=text.encode("utf-8"), check=True)


def corpus_files(dataset: Path) -> dict[str, str]:
    metadata = dataset / "metadata.csv"
    files = {"metadata.csv": digest(metadata)}
    for line in metadata.read_text(encoding="utf-8").splitlines():
        name, text = line.split("|", 1)
        if Path(name).name != name or not name.endswith(".wav") or not text.strip() or f"wav/{name}" in files:
            raise ValueError("Ungültige oder doppelte Zeile in der Datensatz-Metadatei.")
        file = dataset / "wav" / name
        files[f"wav/{name}"] = digest(file)
    return files


def training_plan(python: Path, dataset: Path, checkpoint: Path, output: Path,
                  epochs: int, batch_size: int, environment_lock: Path | None = None) -> Path:
    info = read_json(dataset / "manifest.json")
    if not info["clips"]:
        raise ValueError("Der Datensatz ist leer.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochen und Batchgröße müssen positiv sein.")
    rate = info["settings"]["sample_rate"]
    if rate != 22050:
        raise ValueError("Der Piper-medium-Workflow setzt 22050 Hz voraus.")
    files = corpus_files(dataset)
    if len(files) - 1 != info["clips"]:
        raise ValueError("Clip-Anzahl im Manifest und in metadata.csv stimmen nicht überein.")
    identity = dict(dataset=info["revision"], checkpoint=digest(checkpoint),
                    epochs=epochs, batch_size=batch_size, rate=rate, seed=42,
                    dataset_files=files,
                    environment_sha256=digest(environment_lock) if environment_lock else None,
                    python=str(python), dataset_path=str(dataset), checkpoint_path=str(checkpoint))
    target = output / fingerprint(identity)
    accepted = {}
    report = dataset / "quality.json"
    if report.is_file():
        accepted = {row["file"]: source["source"] for source in read_json(report)
                    for row in source["segments"] if row.get("status") == "accepted"}
    sources = sorted(set(accepted.values()), key=lambda source: fingerprint([42, source]))
    holdout = set(sources[:max(1, len(sources) // 10)]) if len(sources) >= 3 else set()
    lines = (dataset / "metadata.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    selected = [line for line in lines if accepted.get(line.split("|", 1)[0]) in holdout]
    train = [line for line in lines if accepted.get(line.split("|", 1)[0]) not in holdout]
    args = [
        str(python), "-m", "piper.train", "fit", "--seed_everything", str(identity["seed"]),
        "--data.voice_name", info["speaker"],
        "--data.csv_path", str(target / "train.csv"), "--data.audio_dir", str(dataset / "wav"),
        "--data.espeak_voice", "de", "--model.sample_rate", str(rate),
        "--data.batch_size", str(batch_size), "--data.cache_dir", str(target / "cache"),
        "--data.config_path", str(target / "voice.json"), "--trainer.default_root_dir", str(target),
        "--trainer.accelerator", "gpu", "--trainer.devices", "1", "--trainer.deterministic", "true",
        "--trainer.max_epochs", str(epochs), "--model.warmstart_ckpt", str(checkpoint),
        "--model.mos_metric", "none",
    ]
    with staging(target) as folder:
        (folder / "train.csv").write_text("".join(train), encoding="utf-8")
        (folder / "holdout.csv").write_text("".join(selected), encoding="utf-8")
        if environment_lock:
            shutil.copyfile(environment_lock, folder / "requirements.lock")
        write_json(folder / "manifest.json", dict(identity, argv=args, holdout_sources=sorted(holdout),
                                                  train_csv_sha256=digest(folder / "train.csv"),
                                                  holdout_csv_sha256=digest(folder / "holdout.csv")))
    return target


def verify_plan(plan: Path, gpu: bool = False) -> None:
    info = read_json(plan / "manifest.json")
    if (corpus_files(Path(info["dataset_path"])) != info["dataset_files"]
            or digest(Path(info["checkpoint_path"])) != info["checkpoint"]
            or digest(plan / "train.csv") != info["train_csv_sha256"]
            or digest(plan / "holdout.csv") != info["holdout_csv_sha256"]):
        raise ValueError("Datensatz, Split oder Checkpoint weicht vom Trainingsplan ab.")
    lock = info["environment_sha256"]
    if lock:
        path = plan / "requirements.lock"
        if digest(path) != lock:
            raise ValueError("Der Umgebungs-Lock weicht vom Trainingsplan ab.")
        installed = subprocess.check_output([info["python"], "-m", "pip", "freeze", "--all"], text=True)
        if set(installed.splitlines()) != set(path.read_text(encoding="utf-8").splitlines()):
            raise ValueError("Die Trainingsumgebung weicht vom Umgebungs-Lock ab.")
    if gpu:
        subprocess.run([info["python"], "-c",
                        "import torch; print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda'))"],
                       check=True)


def export(python: Path, checkpoint: Path, config: Path, output: Path, training: Path | None) -> Path:
    import onnx

    training_info = read_json(training / "manifest.json") if training else None
    identity = dict(backend="piper", checkpoint=digest(checkpoint), config=digest(config),
                    training=training_info)
    target = output / fingerprint(identity)
    if not (target / "manifest.json").is_file():
        with staging(target) as folder:
            model = folder / "voice.onnx"
            subprocess.run([str(python), "-m", "piper.train.export_onnx", "--checkpoint", str(checkpoint),
                            "--output-file", str(model)], check=True)
            onnx.checker.check_model(str(model))
            shutil.copyfile(config, folder / "voice.onnx.json")
            Piper(python, model).synthesize("Guten Abend. Ich stehe Ihnen zur Verfügung.", folder / "smoke.wav")
            samples, rate = read_wave(folder / "smoke.wav")
            if not samples.any() or rate != read_json(config)["audio"]["sample_rate"]:
                raise ValueError("Der Piper-Synthesetest ist fehlgeschlagen.")
            (folder / "smoke.wav").unlink()
            write_json(folder / "manifest.json", dict(identity, onnx=digest(model)))
    return target


def words(text: str) -> list[str]:
    return "".join(c if c.isalnum() else " " for c in text.casefold()).split()


def edit_distance(reference: Sequence[str], observed: Sequence[str]) -> int:
    previous = list(range(len(observed) + 1))
    for index, token in enumerate(reference, 1):
        row = [index]
        for column, actual in enumerate(observed, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (token != actual)))
        previous = row
    return previous[-1]


def compare(models: Sequence[tuple[str, Synthesizer]], prompts: Sequence[str],
            backend: SpeechBackend, output: Path) -> Path:
    if len(models) < 2 or not prompts or any(not words(prompt) for prompt in prompts):
        raise ValueError("Der Vergleich benötigt mindestens zwei Modelle und gültige Testsätze.")
    identity = {"models": [label for label, _ in models], "prompts": list(prompts)}
    with staging(output) as folder:
        for index, (label, synth) in enumerate(models, 1):
            directory = folder / f"modell-{index}"
            directory.mkdir()
            rows = []
            for number, prompt in enumerate(prompts, 1):
                path = directory / f"{number:03d}.wav"
                start = perf_counter()
                synth.synthesize(prompt, path)
                elapsed = perf_counter() - start
                signal, rate = read_wave(path)
                metrics = measurements(signal, rate)
                transcript = backend.transcribe(path).text
                expected = words(prompt)
                rows.append(dict(prompt=prompt, transcript=transcript, edits=edit_distance(expected, words(transcript)),
                                 words=len(expected), synthesis_seconds=elapsed, audio=metrics, file=path.name))
            duration = sum(row["audio"]["seconds"] for row in rows)
            write_json(directory / "metrics.json", {
                "wer": sum(row["edits"] for row in rows) / sum(row["words"] for row in rows),
                "real_time_factor": sum(row["synthesis_seconds"] for row in rows) / duration if duration else None,
                "utterances": rows,
            })
        write_json(folder / "manifest.json", identity)
    return output

