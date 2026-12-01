"""Opt-in real CPU test using locally synthesized voices and procedural noise."""

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from voicelab.audio import convert, read_wave, write_wave
from voicelab.backends import LocalSpeech
from voicelab.config import Recording, Settings
from voicelab.pipeline import dataset, profile
from voicelab.storage import read_json
from voicelab.tts import Piper

pytestmark = pytest.mark.skipif(os.getenv("VOICELAB_MULTISPEAKER") != "1",
                                reason="Lokale Modelle und zwei Piper-Teststimmen erforderlich")


def test_multispeaker_with_overlap_and_noise(tmp_path):
    settings = replace(Settings.load(Path(os.getenv("VOICELAB_CONFIG", "config/lab.yaml"))),
                       workspace=str(tmp_path), device="cpu", whisper_device="cpu", separate=False,
                       min_seconds=1.25,
                       min_logprob=-1.3, require_complete_sentences=False, require_review=True,
                       min_reference_recordings=2)
    assert settings.segmentation_model and settings.event_model
    voice_models = [Path(os.environ[key]) for key in ("VOICELAB_VOICE_A", "VOICELAB_VOICE_B")]
    rights = "Lokal erzeugte Piper-Testdaten aus Stimmen mit CC0-Trainingskorpora."

    def synth(voice, name, text):
        raw, pcm = tmp_path / f"{name}.raw.wav", tmp_path / f"{name}.wav"
        Piper(Path(sys.executable), voice_models[voice]).synthesize(text, raw)
        convert(raw, pcm, 16000)
        return pcm

    references = []
    for voice in range(2):
        for index, text in enumerate(["Heute bleibt das Fenster bis zum frühen Abend geöffnet.",
                                      "Am Donnerstag erwarten wir eine Nachricht aus Berlin."]):
            path = synth(voice, f"ref-{voice}-{index}", text)
            references.append(Recording(path, rights, str(voice)))

    def signal(voice, name, text):
        audio, _ = read_wave(synth(voice, name, text))
        return audio.astype(np.float32) / np.max(np.abs(audio)) * 18000

    a = signal(0, "a", "Ich stehe Ihnen jederzeit gerne zur Verfügung.")
    b = signal(1, "b", "Morgen findet die Besprechung im großen Konferenzraum statt.")
    c = signal(0, "c", "Bitte warten Sie noch einen kurzen Augenblick.")
    n = min(len(a), len(b))
    overlap = (a[:n] + b[:n]) * .6
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 250, len(c))
    pause = np.zeros(8500)
    source = tmp_path / "dialog.wav"
    mix = np.r_[a, pause, b, pause, overlap, pause, c + noise]
    write_wave(source, np.clip(mix, -32768, 32767), 16000)

    backend = LocalSpeech(settings)
    profiles = tmp_path / "profiles"
    revision = profile(references, settings, backend, profiles)
    assert len(read_json(profiles / revision / "manifest.json")["reference_embeddings"]) == 4
    root = dataset([Recording(source, rights, None)], settings, backend, profiles / revision, "0", "dialog")
    rows = read_json(root / "quality.json")[0]["segments"]
    assert any(row["speaker"] == "0" and not row["reasons"] for row in rows)
    assert any(row.get("speaker") == "1" and "other_speaker" in row["reasons"] for row in rows)
    assert any("overlap" in row["reasons"] for row in rows), rows
    assert read_json(root / "manifest.json")["counts"]["pending"] >= 1
    white_noise = np.random.default_rng(431).normal(0, 3500, 48000).astype(np.int16)
    _, noise_score = backend.events(white_noise)
    assert noise_score >= settings.max_noise_score
    time = np.arange(8000) / 16000
    melody = []
    for frequency in (261.63, 329.63, 392, 523.25, 440, 349.23, 293.66, 261.63) * 2:
        tone = sum(np.sin(2 * np.pi * frequency * harmonic * time) / harmonic ** 1.6
                   for harmonic in range(1, 7))
        melody.append(tone * np.minimum(time * 130, 1) * np.exp(-5 * time))
    music_score, _ = backend.events((np.concatenate(melody) * 10000).astype(np.int16))
    assert music_score >= settings.max_music_score

