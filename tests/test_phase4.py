import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voicelab.audio import read_wave, write_wave
from voicelab.listening import prompts, ram_peak, run_listening
from voicelab.qwen import Qwen, Reference, reference_from_manifest, runtime
from voicelab.qwen_training import prepare_qwen
from voicelab.storage import digest, read_json, write_json


def sample(path: Path, rate: int = 16000) -> None:
    time = np.arange(rate * 4) / rate
    wav = (np.sin(2 * np.pi * 220 * time) * 5000).astype(np.int16)
    write_wave(path, wav, rate)


def test_reference_and_cached_german_synthesis(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    audio = tmp_path / "sample.wav"
    sample(audio)
    manifest = tmp_path / "references.yaml"
    manifest.write_text("default:\n  path: sample.wav\n  rights: fixture\n  text: Guten Morgen.\n"
                        "  training_allowed: false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Freigabe"):
        reference_from_manifest(manifest, "default")
    manifest.write_text(manifest.read_text().replace("false", "true"), encoding="utf-8")
    reference = reference_from_manifest(manifest, "default")
    calls = []

    class Backend:
        def create_voice_clone_prompt(self, **args):
            calls.append(args)
            assert args["ref_audio"][1] == 16000
            assert args["ref_text"] == "Guten Morgen."
            return [object()]

        def generate_voice_clone(self, **args):
            assert args["language"] == "German"
            assert args["max_new_tokens"] == 16
            assert args["non_streaming_mode"] is True
            return [np.r_[np.zeros(240), torch.rand(240).numpy() * .2]], 24000

    monkeypatch.setattr(Qwen, "loaded", property(lambda self: Backend()))
    voice = Qwen(tmp_path, reference, "cpu", max_tokens=16)
    first, second = tmp_path / "one.wav", tmp_path / "two.wav"
    voice.prepare()
    voice.synthesize("Bereit.", first)
    voice.synthesize("Bereit.", second)
    assert len(calls) == 1
    assert digest(first) == digest(second)
    assert read_wave(first)[1] == 24000


def test_blackwell_rejects_older_wheel(monkeypatch):
    props = SimpleNamespace(major=12, minor=0, name="RTX 5060 Ti", total_memory=16 * 1024**3)
    cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda index: props,
                           get_arch_list=lambda: ["sm_89", "sm_90"])
    fake = SimpleNamespace(__version__="2.6.0", version=SimpleNamespace(cuda="12.6"), cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(RuntimeError, match="sm_120"):
        runtime("cuda")
    assert runtime("cpu")["device"] == "cpu"
    fake.version.cuda = "12.8"
    cuda.get_arch_list = lambda: ["sm_120"]
    cuda.is_bf16_supported = lambda: True
    cuda.synchronize = lambda index: None
    fake.bfloat16 = "torch.bfloat16"

    class Tensor:
        def __matmul__(self, other):
            return self

        def transpose(self, first, last):
            return self

    fake.ones = lambda *args, **kwargs: Tensor()
    fake.nn = SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=lambda *args: args[0]))
    assert runtime()["capability"] == [12, 0]


def test_listening_pairs_have_same_format(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg fehlt")
    import voicelab.listening as listening

    script = Path("config/hoertest.yaml")
    assert len(prompts(script)) == 7
    piper = tmp_path / "piper.onnx"
    piper.write_bytes(b"fixture")
    piper.with_suffix(".onnx.json").write_text("{}")
    audio = tmp_path / "ref.wav"
    sample(audio)
    references = tmp_path / "refs.yaml"
    references.write_text("default: {path: ref.wav, rights: fixture, training_allowed: true, text: Guten Morgen.}")
    monkeypatch.setattr(listening, "runtime", lambda device: {"device": "cpu"})
    monkeypatch.setattr(listening, "model_inventory", lambda path: {"test": "fixture"})

    def fake_worker(args, *, check, env):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        spec = Path(args[-1])
        task = read_json(spec)
        assert len(task["prompts"]) == 1
        rate = 22050 if task["backend"] == "piper" else 24000
        sample(spec.parent / (task["prompts"][0]["id"] + ".wav"), rate)
        write_json(spec.parent / "metrics.json", {"runtime": {"device": "cpu"}})

    monkeypatch.setattr(listening, "subprocess", SimpleNamespace(run=fake_worker))
    args = (tmp_path / "tests", script, piper, Path(sys.executable), tmp_path / "qwen", references,
            "default", "cpu")
    with pytest.raises(ValueError, match="CPU-Test"):
        run_listening(*args, None, False, 42, 64, 2, False)
    out = run_listening(*args, 1, False, 42, 64, 2, False)
    assert len(read_json(out / "blind-key.json")) == 1
    assert [read_wave(path)[1] for path in sorted((out / "blind").rglob("*.wav"))] == [24000, 24000]


def test_process_ram_and_qwen_finetune_format(tmp_path):
    import json

    pytest.importorskip("psutil")
    with ram_peak() as memory:
        values = bytearray(1024 * 1024)
        assert len(values) > 0
    assert memory["ram_peak_sampled_bytes"] >= memory["ram_baseline_bytes"] > 0
    root = tmp_path / "package"
    root.mkdir()
    files = {}
    for split in ("train", "validation"):
        folder = root / split
        (folder / "wav").mkdir(parents=True)
        audio = folder / "wav" / "test.wav"
        sample(audio)
        metadata = folder / "metadata.csv"
        metadata.write_text("test.wav|Überprüfung abgeschlossen.\n", encoding="utf-8")
        for path in (audio, metadata):
            files[path.relative_to(root).as_posix()] = digest(path)
    write_json(root / "manifest.json", {"schema": 1, "dataset": "reviewed", "speaker": "fixture", "files": files})
    audio = tmp_path / "ref.wav"
    sample(audio)
    result = prepare_qwen(root, Reference(audio, "", "fixture"), tmp_path / "sft")
    for split in ("train", "validation"):
        row = json.loads((result / f"{split}_raw.jsonl").read_text(encoding="utf-8"))
        assert row["text"] == "Überprüfung abgeschlossen."
        assert (result / row["audio"]).is_file()
        assert (result / row["ref_audio"]).is_file()

