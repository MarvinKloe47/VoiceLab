"""FFmpeg import, lossless intermediate WAVs and segment measurements."""

import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np


def command(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{args[0]} fehlgeschlagen: {result.stderr[-4000:]}")
    return result.stderr


def convert(source: Path, output: Path, rate: int, channels: int = 1, lufs: float | None = None) -> None:
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-y", "-protocol_whitelist", "file",
            "-i", str(source), "-map", "0:a:0"]
    filters = ["aresample=" + str(rate), f"aformat=channel_layouts={'mono' if channels == 1 else 'stereo'}"]
    if lufs is not None:
        normalizer = f"loudnorm=I={lufs}:TP=-2:LRA=11"
        log = command(args + ["-af", ",".join(filters + [normalizer + ":print_format=json"]), "-f", "null", "-"])
        match = re.search(r'\{\s*"input_i".*?\}', log, re.S)
        if match is None:
            raise RuntimeError(f"FFmpeg hat keine Lautheitsmessung geliefert: {source}")
        stats = json.loads(match.group())
        keys = {"input_i": "measured_I", "input_tp": "measured_TP", "input_lra": "measured_LRA",
                "input_thresh": "measured_thresh", "target_offset": "offset"}
        if all(math.isfinite(float(stats[key])) for key in keys):
            measured = ":".join(f"{option}={stats[key]}" for key, option in keys.items())
            filters.append(f"{normalizer}:{measured}:linear=true")
    command(args + ["-loglevel", "error", "-af", ",".join(filters), "-ar", str(rate),
                    "-ac", str(channels), "-c:a", "pcm_s16le", str(output)])


def read_wave(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError(f"PCM16 mono erwartet: {path}")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2"), stream.getframerate()


def split_media(source: Path, output: Path, seconds: int) -> list[Path]:
    """Decode the first stream into PCM chunks without loading the input into RAM."""
    command(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
             "-i", str(source), "-map", "0:a:0", "-af", "aresample=48000:async=1:first_pts=0",
             "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
             "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
             str(output / "part-%06d.wav")])
    return sorted(output.glob("part-*.wav"))


def wave_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes() / stream.getframerate()


def whisper_audio(path: Path) -> np.ndarray:
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
            "-i", str(path), "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"]
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return np.frombuffer(result.stdout, dtype="<f4")


def write_wave(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.astype("<i2", copy=False).tobytes())


def measurements(samples: np.ndarray, rate: int) -> dict[str, float]:
    signal = samples.astype(np.float64) / 32768
    power = float(np.mean(signal ** 2)) if len(signal) else 0
    return {
        "seconds": len(signal) / rate,
        "rms_dbfs": 10 * math.log10(max(power, 1e-12)),
        "clipped_fraction": float(np.mean(np.abs(signal) >= 32767 / 32768)) if len(signal) else 0,
    }

