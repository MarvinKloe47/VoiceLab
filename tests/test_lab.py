import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voicelab.audio import convert, measurements, read_wave, write_wave
from voicelab.backends import Transcript, device_for
from voicelab.cli import main
from voicelab.config import Recording, Settings, recordings
from voicelab.pipeline import dataset, identify, profile
from voicelab.storage import fingerprint, read_json, staging
from voicelab.tts import Piper, compare, edit_distance, export, training_plan


class TestSpeech:
    __test__ = False

    def __init__(self):
        self.imports = 0
        self.transcriptions = 0
        self.fail = False

    def vocal(self, source, directory):
        self.imports += 1
        return source

    def segments(self, samples):
        return [(0, len(samples))]

    def embedding(self, samples):
        return np.array([1.0, 0.0])

    def transcribe(self, path):
        self.transcriptions += 1
        if self.fail:
            raise RuntimeError("simulated interruption")
        return Transcript("Guten Abend.", -0.2, 0.01)


def tone(path: Path, rate: int = 16000) -> None:
    write_wave(path, np.rint(4500 * np.sin(2 * np.pi * 440 * np.arange(rate * 3) / rate)), rate)


@pytest.mark.parametrize("suffix", ["wav", "mp3", "mp4"])
def test_import(tmp_path, suffix):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg fehlt")
    source = tmp_path / "source.wav"
    tone(source)
    media = tmp_path / f"media.{suffix}"
    if suffix == "wav":
        media = source
    elif suffix == "mp3":
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(source), str(media)], check=True)
    else:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=32x32",
                        "-i", str(source), "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(media)], check=True)
    output = tmp_path / "converted.wav"
    convert(media, output, 22050, lufs=-23)
    samples, rate = read_wave(output)
    assert rate == 22050
    assert 2.9 < len(samples) / rate < 3.2
    assert -30 < measurements(samples, rate)["rms_dbfs"] < -15


def test_pipeline_resume_and_training_plan(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg fehlt")
    settings = Settings(workspace=str(tmp_path), whisper_model=str(tmp_path / "whisper"),
                        demucs_repo=str(tmp_path / "demucs"))
    source = tmp_path / "voice.wav"
    tone(source)
    backend = TestSpeech()
    root = tmp_path / "profiles"
    revision = profile([Recording(source, "Testton", "jarvis")], settings, backend, root)
    records = [Recording(source, "Testton", None)]

    def run():
        return dataset(records, settings, backend, root / revision, "jarvis", "test")

    backend.fail = True
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run()
    backend.fail = False
    target = run()
    assert run() == target
    assert backend.imports == 1
    assert backend.transcriptions == 2
    assert read_json(target / "manifest.json")["clips"] == 1
    filename, text = (target / "metadata.csv").read_text().strip().split("|")
    assert text == "Guten Abend."
    assert read_wave(target / "wav" / filename)[1] == 22050
    assert read_json(target / "quality.json")[0]["segments"][0]["reasons"] == []
    checkpoint = tmp_path / "base.ckpt"
    checkpoint.write_bytes(b"test fixture")
    plan = training_plan(Path("python"), target, checkpoint, tmp_path / "training", 10, 2)
    args = read_json(plan / "manifest.json")["argv"]
    assert args[args.index("--data.espeak_voice") + 1] == "de"
    assert args[args.index("--model.warmstart_ckpt") + 1] == str(checkpoint)
    assert args[args.index("--model.mos_metric") + 1] == "none"
    assert args[args.index("--trainer.max_epochs") + 1] == "10"


def test_rights_settings_and_cli(tmp_path, capsys):
    config = tmp_path / "custom.yaml"
    config.write_text("workspace: output\ndevice: cpu\n")
    assert Settings.load(config).workspace == str(tmp_path / "output")
    assert device_for("cpu") == "cpu"
    source = tmp_path / "voice.wav"
    tone(source)
    manifest = tmp_path / "sources.yaml"
    manifest.write_text("- path: voice.wav\n  rights: original\n  training_allowed: false\n")
    with pytest.raises(ValueError, match="Freigabe"):
        recordings(manifest, references=False)
    manifest.write_text("- path: voice.wav\n  rights: original\n  training_allowed: true\n")
    assert recordings(manifest, references=False)[0].path == source
    main(["--config", str(config), "doctor"])
    assert "FFmpeg" in capsys.readouterr().out


def test_speaker_ties_and_metrics():
    signal = np.array([32767, -32768, 0, 0], dtype=np.int16)
    assert measurements(signal, 4)["clipped_fraction"] == 0.5
    assert measurements(np.zeros(4), 4)["rms_dbfs"] == -120
    settings = Settings()
    vector = np.array([1.0, 0.0])
    assert identify(vector, {"a": vector, "b": vector}, settings) == (None, 1)
    assert identify(vector, {"a": vector, "b": vector[::-1]}, settings) == ("a", 1)
    assert identify(vector, {"b": vector[::-1]}, settings) == (None, 0)


def test_atomic_publication(tmp_path):
    target = tmp_path / "result"
    with pytest.raises(RuntimeError), staging(target) as folder:
        (folder / "manifest.json").write_text("{}")
        raise RuntimeError
    assert not target.exists()
    with staging(target) as folder:
        (folder / "manifest.json").write_text('{"first": true}')
    with staging(target) as folder:
        (folder / "manifest.json").write_text('{"second": true}')
    assert read_json(target / "manifest.json") == {"first": True}
    assert fingerprint({"x": 1, "y": 2}) == fingerprint({"y": 2, "x": 1})


def test_compare(tmp_path):
    class Synth:
        def synthesize(self, text, output):
            tone(output)

    output = compare([("a", Synth()), ("b", Synth())], ["Guten Abend.", "Guten Morgen."],
                     TestSpeech(), tmp_path / "comparison")
    metrics = read_json(output / "modell-1" / "metrics.json")
    assert metrics["wer"] == 0.25
    assert metrics["real_time_factor"] > 0
    assert edit_distance(["a", "b"], ["b", "c", "d"]) == 3


def test_transcript_cache_survives_later_segment_failure(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg fehlt")

    class InterruptedSpeech(TestSpeech):
        def segments(self, samples):
            middle = len(samples) // 2
            return [(0, middle), (middle, len(samples))]

        def transcribe(self, path):
            if self.transcriptions == 1:
                self.transcriptions += 1
                raise RuntimeError("second segment interrupted")
            return super().transcribe(path)

    backend = InterruptedSpeech()
    settings = Settings(workspace=str(tmp_path), separate=False, min_seconds=1,
                        whisper_model=str(tmp_path / "whisper"))
    source = tmp_path / "voice.wav"
    tone(source)
    root = tmp_path / "profiles"
    revision = profile([Recording(source, "Testsignal", "jarvis")], settings, backend, root)
    sources = [Recording(source, "Testsignal", None)]
    with pytest.raises(RuntimeError, match="second segment"):
        dataset(sources, settings, backend, root / revision, "jarvis", "test")
    result = dataset(sources, settings, backend, root / revision, "jarvis", "test")
    assert read_json(result / "manifest.json")["clips"] == 1
    assert any("duplicate" in row["reasons"] for row in read_json(result / "quality.json")[0]["segments"])
    assert backend.transcriptions == 3


def test_export_publishes_after_validation(tmp_path, monkeypatch):
    import voicelab.tts as tts

    calls = []
    checkpoint = tmp_path / "final.ckpt"
    config = tmp_path / "voice.json"
    checkpoint.write_bytes(b"test checkpoint")
    config.write_text('{"audio": {"sample_rate": 16000}}')

    def convert_checkpoint(args, *, check):
        assert check and args[2] == "piper.train.export_onnx"
        calls.append("convert")
        Path(args[-1]).write_bytes(b"test graph")

    def validate(model):
        assert Path(model).read_bytes() == b"test graph"
        calls.append("validate")

    def synthesize(self, text, output):
        assert self.model.with_suffix(".onnx.json").is_file()
        calls.append("synthesize")
        tone(output)

    monkeypatch.setitem(sys.modules, "onnx", SimpleNamespace(checker=SimpleNamespace(check_model=validate)))
    monkeypatch.setattr(tts.subprocess, "run", convert_checkpoint)
    monkeypatch.setattr(Piper, "synthesize", synthesize)
    root = tmp_path / "models"
    result = export(Path("python"), checkpoint, config, root, None)
    assert export(Path("python"), checkpoint, config, root, None) == result
    assert calls == ["convert", "validate", "synthesize"]
    assert {file.name for file in result.iterdir()} == {"voice.onnx", "voice.onnx.json", "manifest.json"}

