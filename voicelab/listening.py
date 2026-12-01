"""Shared-script listening test, with separate processes for per-backend memory measurements."""

import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import yaml

from .audio import command, convert, measurements, read_wave
from .qwen import Qwen, model_inventory, reference_audio, reference_from_manifest, runtime
from .storage import digest, fingerprint, identifier, read_json, staging, write_json
from .tts import Piper


def prompts(path: Path) -> list[dict]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Der Hörtest braucht eine Liste von Textproben.")
    names = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Jede Probe braucht ID, Situation und Text.")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "situation", "text")):
            raise ValueError("Jede Probe braucht ID, Situation und Text.")
        name = identifier(row["id"])
        if name in names:
            raise ValueError(f"Doppelte Hörtest-ID: {name}")
        names.add(name)
    return rows


@contextmanager
def ram_peak():
    import psutil

    process = psutil.Process()
    done = threading.Event()

    def rss() -> int:
        values = [process, *process.children(recursive=True)]
        total = 0
        for child in values:
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    baseline = rss()
    result = {"ram_baseline_bytes": baseline, "ram_peak_sampled_bytes": baseline}

    def sample() -> None:
        while not done.is_set():
            result["ram_peak_sampled_bytes"] = max(result["ram_peak_sampled_bytes"], rss())
            done.wait(.025)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield result
    finally:
        done.set()
        monitor.join()
        result["ram_peak_sampled_bytes"] = max(result["ram_peak_sampled_bytes"], rss())


def speed_change(source: Path, output: Path, speed: float) -> None:
    if not 0.8 <= speed <= 1.2:
        raise ValueError("Tempo muss zwischen 0,8 und 1,2 liegen.")
    command(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
             "-af", f"atempo={speed}", "-c:a", "pcm_s16le", str(output)])


def metrics(call, cuda: bool) -> dict:
    if cuda:
        import torch
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    with ram_peak() as memory:
        start = perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize(0)
        seconds = perf_counter() - start
    return dict(memory, seconds=seconds,
                vram_peak_allocated_bytes=torch.cuda.max_memory_allocated(0) if cuda else None,
                vram_peak_reserved_bytes=torch.cuda.max_memory_reserved(0) if cuda else None)


def worker(spec: Path) -> None:
    data = read_json(spec)
    folder = spec.parent
    if data["backend"] == "piper":
        synth = Piper(Path(data["python"]), Path(data["model"]))
        info = {"device": "cpu", "process_per_clip": True}
        prep = None
    else:
        synth = Qwen(Path(data["model"]), reference_from_manifest(Path(data["references"]), data["reference"]),
                     data["device"], data["x_vector_only"], data["seed"], data["max_tokens"], data["threads"])
        info = synth.device_info
        prep = metrics(synth.prepare, info["device"].startswith("cuda"))
    rows = []
    for item in data["prompts"]:
        name = item["id"] + ".wav"
        raw = folder / name
        result = metrics(lambda: synth.synthesize(item["text"], raw), info["device"].startswith("cuda"))
        samples, rate = read_wave(raw)
        audio = measurements(samples, rate)
        seconds = audio["seconds"]
        if seconds <= 0:
            raise ValueError(f"Leere Hörprobe: {name}")
        result.update(id=item["id"], audio_seconds=seconds, real_time_factor=result["seconds"] / seconds,
                      sample_rate=rate, rms_dbfs=audio["rms_dbfs"], clipped_fraction=audio["clipped_fraction"])
        rows.append(result)
    seconds = sum(row["seconds"] for row in rows)
    audio_seconds = sum(row["audio_seconds"] for row in rows)
    summary = dict(generation_seconds=seconds, audio_seconds=audio_seconds,
                   real_time_factor=seconds / audio_seconds,
                   ram_peak_sampled_bytes=max(row["ram_peak_sampled_bytes"] for row in rows),
                   vram_peak_allocated_bytes=max((row["vram_peak_allocated_bytes"] for row in rows
                                                 if row["vram_peak_allocated_bytes"] is not None), default=None),
                   vram_peak_reserved_bytes=max((row["vram_peak_reserved_bytes"] for row in rows
                                                if row["vram_peak_reserved_bytes"] is not None), default=None))
    write_json(folder / "metrics.json", dict(runtime=info, preparation=prep, summary=summary, samples=rows))


def run_listening(output: Path, script: Path, piper: Path, piper_python: Path, qwen: Path,
                  references: Path, reference_id: str, device: str, limit: int | None,
                  allow_cpu_suite: bool, seed: int, max_tokens: int, threads: int,
                  x_vector_only: bool) -> Path:
    rows = prompts(script)
    if limit is not None:
        if limit < 1:
            raise ValueError("Das Hörtest-Limit muss positiv sein.")
        rows = rows[:limit]
    if seed < 0 or threads < 1 or max_tokens < 1:
        raise ValueError("Seed, Threadzahl oder Tokenlimit ungültig.")
    info = runtime(device)
    if info["device"] == "cpu" and len(rows) > 1 and not allow_cpu_suite:
        raise ValueError("Für einen kurzen CPU-Test --limit 1 setzen; für die ganze Reihe --allow-cpu-suite.")
    reference = reference_from_manifest(references, reference_id)
    reference_audio(reference)
    if not x_vector_only and not reference.text:
        raise ValueError("Für ICL ist das wortgetreue Referenztranskript erforderlich.")
    identity = dict(prompts=rows, seed=seed, max_tokens=max_tokens, threads=threads, runtime=info,
                    x_vector_only=x_vector_only, reference_sha256=digest(reference.path), rights=reference.rights,
                    reference_id=reference_id, reference_text_sha256=fingerprint(reference.text),
                    piper_sha256=digest(piper), piper_config_sha256=digest(Path(str(piper) + ".json")),
                    qwen_files=model_inventory(qwen), piper_python=str(piper_python.resolve()))
    # Each run gets its own timings, even for an identical configuration.
    from uuid import uuid4

    target = output / f"{fingerprint(identity)[:12]}-{uuid4().hex[:8]}"
    with staging(target) as folder:
        for engine, model in (("piper", piper), ("qwen", qwen)):
            raw = folder / "raw" / engine
            raw.mkdir(parents=True)
            spec = raw / "job.json"
            write_json(spec, dict(backend=engine, model=str(model.resolve()), python=str(piper_python.resolve()),
                                  references=str(references.resolve()), reference=reference_id, device=info["device"].split(":")[0],
                                  seed=seed, max_tokens=max_tokens, threads=threads,
                                  x_vector_only=x_vector_only, prompts=rows))
            offline = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            subprocess.run([sys.executable, "-m", "voicelab.listening", str(spec)], check=True, env=offline)
            spec.unlink()
        key = {}
        for item in rows:
            name = item["id"]
            sample = folder / "blind" / name
            sample.mkdir(parents=True)
            engines = sorted(("piper", "qwen"), key=lambda engine: fingerprint([seed, name, engine]))
            key[name] = dict(zip(("A", "B"), engines))
            for label, engine in key[name].items():
                convert(folder / "raw" / engine / f"{name}.wav", sample / f"{label}.wav", 24000, lufs=-23)
        write_json(folder / "blind-key.json", key)
        header = "ID\tSituation\tA Natürlichkeit 1–5\tB Natürlichkeit 1–5\tVorzug A/B\tNotiz zu Betonung, Tempo und Prosodie\n"
        (folder / "hoertest.tsv").write_text(header + "".join(
            f"{row['id']}\t{row['situation']}\t\t\t\t\n" for row in rows), encoding="utf-8")
        write_json(folder / "manifest.json", identity)
    return target


if __name__ == "__main__":
    worker(Path(sys.argv[1]))

