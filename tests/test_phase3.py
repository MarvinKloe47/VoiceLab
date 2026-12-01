import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from voicelab.audio import write_wave
from voicelab.backends import Transcript
from voicelab.config import Recording, Settings
from voicelab.package_runner import command, verify
from voicelab.phonetics import combinations, coverage
from voicelab.pipeline import dataset
from voicelab.quality import clip_quality, ordered, statistics
from voicelab.review import Reviews, republish
from voicelab.storage import digest, read_json, write_json
from voicelab.training_package import export_package


def test_ranking_duration_and_phone_boundaries():
    best = dict(id="clean", status="accepted", speaker_score=.95, logprob=-.15,
                metrics={"seconds": 2, "rms_dbfs": -22, "noise_score": .1})
    other = dict(id="noisy", status="pending", speaker_score=.71, logprob=-.85,
                 metrics={"seconds": 3, "rms_dbfs": -29, "noise_score": .6})
    assert clip_quality(best)["score"] > clip_quality(other)["score"]
    assert ordered([other, best])[0] == best
    assert statistics([best, other])["accepted"] == {"clips": 1, "seconds": 2}
    assert set(combinations([["ʃ", "l"], ["aɪ", "s"]], 2)) == {("ʃ", "l"), ("aɪ", "s")}


def test_long_video_keeps_absolute_timeline(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg fehlt")

    class Stub:
        def segments(self, samples):
            return [(0, min(len(samples), 3 * 16000))]

        def embedding(self, samples):
            return np.array([1.0, 0.0])

        def transcribe(self, path):
            return Transcript("Wir prüfen die Nachricht.", -.2, .01)

    source = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=1",
                    "-f", "lavfi", "-i", "sine=frequency=350:sample_rate=48000:duration=34",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(source)], check=True)
    profile = tmp_path / "profile"
    profile.mkdir()
    write_json(profile / "manifest.json", {"speakers": {"target": [1.0, 0.0]}})
    settings = Settings(workspace=str(tmp_path), separate=False, chunk_seconds=30, require_review=True)
    output = dataset([Recording(source, "Prozedurales Testsignal", None)], settings, Stub(), profile, "target", "long")
    report = read_json(output / "quality.json")[0]
    assert len(report["segments"]) == 2
    first, second = report["segments"]
    assert first["start"] == 0
    assert second["start"] == pytest.approx(30, abs=.05)
    assert "chunk_edge" in second["reasons"]
    assert second["status"] == "rejected"
    db = Reviews(tmp_path / "reviews.sqlite3")
    db.save(output, first["id"], "approved", 5, "geprüft", "Ich prüfe die Nachricht.")
    revision = republish(tmp_path, output)
    assert "|Ich prüfe die Nachricht." in (revision / "metadata.csv").read_text(encoding="utf-8")
    timeline = list(csv.DictReader((revision / "timeline.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert timeline[1]["source_name"] == "long.mp4"
    assert read_json(revision / "manifest.json")["durations"]["accepted"]["seconds"] == 3


def test_portable_package_with_real_phonemes(tmp_path):
    import os

    executable = os.getenv("VOICELAB_ESPEAK") or shutil.which("espeak-ng")
    if not executable:
        pytest.skip("eSpeak NG fehlt")
    data = tmp_path / "input"
    (data / "wav").mkdir(parents=True)
    texts = ["Ich prüfe die Nachricht.", "Der Schlüssel liegt bereit.", "Ruhig bleibt der Himmel."]
    reports, sources = [], []
    for index, text in enumerate(texts):
        name = f"{index}.wav"
        wav = data / "wav" / name
        write_wave(wav, np.zeros(22050 + index, dtype=np.int16), 22050)
        group = "first" if index < 2 else "second"
        source = f"sha-{index}"
        sources.append(dict(sha256=source, session=group, rights="Testsignal"))
        reports.append(dict(source=source, segments=[dict(status="accepted", text=text, file=name,
                            audio_sha256=digest(wav), start=0, end=1,
                            review={"decision": "approved"})]))
    (data / "metadata.csv").write_text("".join(f"{i}.wav|{text}\n" for i, text in enumerate(texts)), encoding="utf-8")
    write_json(data / "manifest.json", dict(revision="test", clips=3, speaker="target", sources=sources,
                                           settings={"sample_rate": 22050}))
    write_json(data / "quality.json", reports)
    checkpoint = tmp_path / "fixture.ckpt"
    checkpoint.write_bytes(b"fixture, never loaded")
    lock = tmp_path / "requirements.lock"
    lock.write_text("piper-tts==1.8.0\n")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("Ich prüfe die Nachricht.\nÄußerst flinke Pferde pflügen.\n", encoding="utf-8")
    opts = (data, tmp_path / "out", checkpoint, "Testfixture", lock, prompts,
            Path(executable), .15, 42, 100, 4)
    package = export_package(*opts)
    assert export_package(*opts) == package
    manifest = verify(package)
    assert manifest["splits"]["validation"]["clips"] == 1
    assert manifest["splits"]["train"]["clips"] == 2
    assert Path(command(package, manifest)[command(package, manifest).index("--data.csv_path") + 1]).parent.name == "train"
    phonetics = coverage(package / "train" / "metadata.csv", prompts, Path(executable))
    assert phonetics["ngrams"]["1"]["covered"] > 0
    assert phonetics["ngrams"]["2"]["missing"]
    train_sources = read_json(package / "train" / "provenance.json")
    val_sources = read_json(package / "validation" / "provenance.json")
    assert {row["session"] for row in train_sources}.isdisjoint(row["session"] for row in val_sources)
    portable = tmp_path / "copied to gpu"
    shutil.copytree(package, portable)
    assert subprocess.run([sys.executable, str(portable / "run_piper.py")], check=False).returncode == 0
    (portable / "train" / "metadata.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Prüfsumme"):
        verify(portable)
    reports[0]["segments"][0]["review"] = None
    write_json(data / "quality.json", reports)
    with pytest.raises(ValueError, match="manuelle Freigabe"):
        export_package(*opts)

