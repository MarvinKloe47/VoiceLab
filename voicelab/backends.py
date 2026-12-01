"""Local production adapters. Heavy dependencies load only when needed."""

import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import whisper_audio
from .analysis_models import Events, Turns
from .config import Settings


@dataclass(frozen=True)
class Transcript:
    text: str
    logprob: float
    no_speech: float


class SpeechBackend(Protocol):
    def vocal(self, source: Path, directory: Path) -> Path: ...
    def segments(self, samples: np.ndarray) -> list[tuple[int, int]]: ...
    def embedding(self, samples: np.ndarray) -> np.ndarray: ...
    def transcribe(self, path: Path) -> Transcript: ...
    def turns(self, samples: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int, float]]: ...
    def events(self, samples: np.ndarray) -> tuple[float, float]: ...


def device_for(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    import torch

    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("CUDA wurde ausgewählt, ist aber nicht verfügbar.")
    return "cuda" if available else "cpu"


class LocalSpeech:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def turn_model(self) -> Turns:
        return Turns(self.settings.segmentation_model, self.settings.overlap_probability)

    @cached_property
    def event_classifier(self) -> Events:
        return Events(self.settings.event_model)

    def turns(self, samples: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int, float]]:
        return self.turn_model.analyze(samples, spans)

    def events(self, samples: np.ndarray) -> tuple[float, float]:
        return self.event_classifier.scores(samples)

    def vocal(self, source: Path, directory: Path) -> Path:
        device = device_for(self.settings.device)
        logging.info("Demucs auf %s", device)
        output = directory / "stems"
        if not Path(self.settings.demucs_repo).is_dir():
            raise FileNotFoundError(f"Lokales Demucs-Repository fehlt: {self.settings.demucs_repo}")
        # Demucs 4 loads the original serialized model structure from a trusted repository.
        environment = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        subprocess.run([
            sys.executable, "-m", "demucs", "--repo", self.settings.demucs_repo,
            "-n", self.settings.demucs_model, "-d", device, "--two-stems", "vocals",
            "--segment", "7", "--shifts", "0", "-o", str(output), str(source),
        ], check=True, env=environment)
        return output / self.settings.demucs_model / source.stem / "vocals.wav"

    @cached_property
    def vad(self):
        from silero_vad import load_silero_vad

        return load_silero_vad(onnx=True)

    def segments(self, samples: np.ndarray) -> list[tuple[int, int]]:
        from silero_vad import get_speech_timestamps

        timestamps = get_speech_timestamps(
            samples.astype(np.float32) / 32768, self.vad, sampling_rate=16000,
            min_speech_duration_ms=500, min_silence_duration_ms=300,
            speech_pad_ms=100, max_speech_duration_s=self.settings.max_seconds,
        )
        return [(item["start"], item["end"]) for item in timestamps]

    @cached_property
    def encoder(self):
        from resemblyzer import VoiceEncoder

        return VoiceEncoder(device="cpu", verbose=False)

    def embedding(self, samples: np.ndarray) -> np.ndarray:
        return self.encoder.embed_utterance(samples.astype(np.float32) / 32768)

    @cached_property
    def whisper(self):
        from faster_whisper import WhisperModel

        folder = Path(self.settings.whisper_model)
        for name in ("model.bin", "config.json", "tokenizer.json"):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"Whisper-Datei fehlt: {folder / name}")
        device = device_for(self.settings.whisper_device)
        model = WhisperModel(str(folder), local_files_only=True, device=device,
                             compute_type="float16" if device == "cuda" else "int8", cpu_threads=4)
        if "de" not in model.supported_languages:
            raise ValueError("Für deutsche Transkription ist ein mehrsprachiges Whisper-Modell erforderlich.")
        return model

    def transcribe(self, path: Path) -> Transcript:
        segments, _ = self.whisper.transcribe(
            whisper_audio(path), language="de", beam_size=5, condition_on_previous_text=False,
            temperature=0, log_prob_threshold=None, no_speech_threshold=None,
        )
        items = list(segments)
        return Transcript(" ".join(item.text.strip() for item in items),
                          min((item.avg_logprob for item in items), default=-100),
                          max((item.no_speech_prob for item in items), default=1))

