"""Offline adapter for the experimental Qwen3-TTS 12 Hz 0.6B Base model."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from threading import RLock

import numpy as np
import yaml

from .audio import read_wave, write_wave
from .storage import digest, identifier, read_json

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
SYNTHESIS_LOCK = RLock()


@dataclass(frozen=True)
class Reference:
    path: Path
    text: str
    rights: str


def reference_from_manifest(manifest: Path, name: str) -> Reference:
    identifier(name)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    row = data.get(name) if isinstance(data, dict) else None
    if not isinstance(row, dict) or row.get("training_allowed") is not True:
        raise ValueError(f"Referenz {name!r} fehlt oder hat keine Freigabe für Stimmtraining.")
    rights = row.get("rights")
    if not isinstance(rights, str) or not rights.strip():
        raise ValueError("Für den Stimmklon ist ein Rechtebeleg erforderlich.")
    filename = row.get("path")
    if not isinstance(filename, str) or "://" in filename or filename.startswith(("//", "\\\\")):
        raise ValueError("Die Referenz muss eine lokale WAV-Datei sein.")
    path = (manifest.parent / filename).resolve(strict=True)
    if path.suffix.lower() != ".wav" or not path.is_file():
        raise ValueError("Lokale WAV-Referenz erwartet.")
    text = row.get("text", "")
    if not isinstance(text, str):
        raise ValueError("Referenztranskript muss Text sein.")
    return Reference(path, text.strip(), rights.strip())


def reference_audio(reference: Reference) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(reference.path), "rb") as stream:
        duration = stream.getnframes() / stream.getframerate()
    if not 3 <= duration <= 30:
        raise ValueError("Die Referenz muss zwischen 3 und 30 Sekunden lang sein.")
    samples, rate = read_wave(reference.path)
    if not samples.any():
        raise ValueError("Die WAV-Referenz enthält kein Signal.")
    return samples.astype(np.float32) / 32768, rate


def model_files(path: Path) -> tuple[str, ...]:
    files = ("config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
             "tokenizer_config.json", "merges.txt", "vocab.json", "speech_tokenizer/config.json",
             "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json",
             "speech_tokenizer/configuration.json")
    for name in files:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Lokale Qwen-Modell-Datei fehlt: {path / name}")
    config = read_json(path / "config.json")
    if (config.get("tts_model_type") != "base" or config.get("tts_model_size") != "0b6"
            or config.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz"):
        raise ValueError("Erwartet wird Qwen3-TTS 12 Hz 0.6B Base.")
    return files


def model_inventory(path: Path) -> dict[str, str]:
    return {name: digest(path / name) for name in model_files(path)}


def runtime(requested: str = "auto") -> dict:
    import torch

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("Gerät muss auto, cpu oder cuda sein.")
    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "device": "cpu",
            "dtype": "float32", "attention": "sdpa"}
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        return info
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA ist nicht verfügbar. NVIDIA-Treiber und PyTorch-Wheel prüfen.")
    props = torch.cuda.get_device_properties(0)
    capability = (props.major, props.minor)
    arches = torch.cuda.get_arch_list()
    cuda_version = tuple(map(int, (torch.version.cuda or "0.0").split(".")[:2]))
    if capability == (12, 0) and (cuda_version < (12, 8) or "sm_120" not in arches):
        raise RuntimeError(f"{props.name} benötigt ein Blackwell-Wheel mit sm_120 und CUDA ab 12.8; "
                           f"gefunden: CUDA {torch.version.cuda}, {arches}.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        # Exercise the actual dtype, matrix multiplication and SDPA used by inference.
        probe = torch.ones((1, 1, 8, 32), device="cuda:0", dtype=dtype)
        torch.nn.functional.scaled_dot_product_attention(probe, probe, probe)
        probe @ probe.transpose(-2, -1)
        torch.cuda.synchronize(0)
    except RuntimeError as error:
        raise RuntimeError(f"CUDA-Kerneltest auf {props.name} fehlgeschlagen: {error}") from error
    return dict(info, device="cuda:0", dtype=str(dtype).removeprefix("torch."), gpu=props.name,
                capability=list(capability), arches=arches, total_vram_bytes=props.total_memory)


@lru_cache(maxsize=2)
def _load_model(path: Path, device: str, dtype: str, threads: int):
    import torch
    from qwen_tts import Qwen3TTSModel

    if device == "cpu":
        torch.set_num_threads(threads)
    return Qwen3TTSModel.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True,
        device_map=device, dtype=getattr(torch, dtype), attn_implementation="sdpa",
    )


@dataclass(frozen=True)
class Qwen:
    model: Path
    reference: Reference
    device: str = "auto"
    x_vector_only: bool = False
    seed: int = 42
    max_tokens: int = 512
    threads: int = 2

    @cached_property
    def device_info(self) -> dict:
        return runtime(self.device)

    @cached_property
    def loaded(self):
        model_files(self.model)
        return _load_model(self.model.resolve(), self.device_info["device"], self.device_info["dtype"], self.threads)

    @cached_property
    def prompt(self):
        waveform = reference_audio(self.reference)
        if not self.x_vector_only and not self.reference.text:
            raise ValueError("Für ICL ist das wortgetreue Referenztranskript erforderlich.")
        return self.loaded.create_voice_clone_prompt(
            ref_audio=waveform, ref_text=self.reference.text or None, x_vector_only_mode=self.x_vector_only,
        )

    def prepare(self) -> None:
        with SYNTHESIS_LOCK:
            _ = self.prompt

    def synthesize(self, text: str, output: Path) -> None:
        import torch

        if not text.strip() or self.max_tokens < 1 or self.threads < 1 or self.seed < 0:
            raise ValueError("Text, Seed, Threadzahl oder Tokenlimit ungültig.")
        devices = [0] if self.device_info["device"].startswith("cuda") else []
        with SYNTHESIS_LOCK, torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.random.default_generator.manual_seed(self.seed)
            if devices:
                torch.cuda.manual_seed(self.seed)
            waves, rate = self.loaded.generate_voice_clone(
                text=text.strip(), language="German", voice_clone_prompt=self.prompt,
                non_streaming_mode=True, max_new_tokens=self.max_tokens,
            )
            if devices:
                torch.cuda.synchronize(0)
        signal = np.asarray(waves[0])
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all() or not signal.any():
            raise ValueError("Qwen hat kein gültiges Monosignal erzeugt.")
        write_wave(output, np.rint(np.clip(signal, -1, 1) * 32767), rate)

