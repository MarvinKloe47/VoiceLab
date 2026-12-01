"""Opt-in smoke test with the installed models and generated German speech."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from voicelab.backends import LocalSpeech
from voicelab.config import Recording, Settings
from voicelab.pipeline import dataset, profile
from voicelab.storage import read_json
from voicelab.tts import Piper

pytestmark = pytest.mark.skipif(os.getenv("VOICELAB_MODEL_SMOKE") != "1",
                                reason="Lokale Gewichte und espeak-ng erforderlich")


def test_local_models(tmp_path):
    import sys
    from dataclasses import replace

    piper_model = os.getenv("VOICELAB_SMOKE_PIPER")
    espeak = shutil.which("espeak-ng")
    assert piper_model or espeak, "eSpeak NG oder ein freigegebenes Piper-Testmodell erforderlich"
    settings = replace(Settings.load(Path(os.getenv("VOICELAB_CONFIG", "config/lab.yaml"))),
                       workspace=str(tmp_path), device="cpu", whisper_device="cpu",
                       min_seconds=1.2, min_speaker_score=0.55, min_logprob=-1.3,
                       min_reference_recordings=1, require_review=False, require_complete_sentences=False,
                       segmentation_model="", event_model="")
    reference = tmp_path / "reference.wav"
    source = tmp_path / "source.wav"
    for path, text in [
        (reference, "Guten Morgen. Ich habe heute viel Zeit und helfe Ihnen gerne weiter."),
        (source, "Guten Abend. Ich stehe Ihnen gern zur Verfügung. Bitte warten Sie einen Augenblick."),
    ]:
        if piper_model:
            Piper(Path(sys.executable), Path(piper_model)).synthesize(text, path)
        else:
            subprocess.run([espeak, "-v", "de", "-s", "145", "-w", str(path), text], check=True)
    backend = LocalSpeech(settings)
    root = tmp_path / "profiles"
    revision = profile([Recording(reference, "lokal erzeugte Teststimme", "test")], settings, backend, root)
    output = dataset([Recording(source, "lokal erzeugte Teststimme", None)], settings,
                     backend, root / revision, "test", "smoke")
    assert read_json(output / "manifest.json")["clips"] > 0
    metadata = (output / "metadata.csv").read_text(encoding="utf-8")
    assert any(word in metadata.casefold() for word in ("verfügung", "augenblick"))

