"""Build speaker profiles, resume media processing and publish a Piper corpus."""

import tempfile
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from . import __version__
from .audio import convert, measurements, read_wave, split_media, wave_duration, write_wave
from .backends import SpeechBackend
from .config import Recording, Settings
from .storage import digest, fingerprint, identifier, read_json, staging, write_json
from .review import HARD_REASONS, flag_duplicates, publish


def unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Ungültiges Sprecher-Embedding.")
    return vector / norm


def identify(vector: np.ndarray, profiles: dict[str, np.ndarray], settings: Settings) -> tuple[str | None, float]:
    vector = unit(vector)
    scores = sorted(((float(vector @ profile), name) for name, profile in profiles.items()), reverse=True)
    score, name = scores[0]
    if score < settings.min_speaker_score or (len(scores) > 1 and score - scores[1][0] < settings.speaker_margin):
        return None, score
    return name, score


def inventory(records: list[Recording]) -> list[dict[str, Any]]:
    rows = [dict(sha256=digest(record.path), rights=record.rights, speaker=record.speaker,
                 session=record.session, label=record.label or record.path.name)
            for record in records]
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Das Manifest enthält identische Aufnahmen.")
    return rows


def versions() -> dict[str, str]:
    packages = ("numpy", "torch", "torchaudio", "demucs", "silero-vad", "resemblyzer", "faster-whisper",
                "ctranslate2", "onnxruntime", "librosa", "piper-tts", "transformers")
    result = {"voicelab": __version__}
    for name in packages:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def model_files(directory: str) -> dict[str, str]:
    root = Path(directory)
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob("*"))
            if path.is_file() and ".cache" not in path.relative_to(root).parts}


def profile(records: list[Recording], settings: Settings, backend: SpeechBackend, output: Path) -> str:
    provenance = inventory(records)
    identity = {"references": provenance, "software": versions(), "config": asdict(settings)}
    vectors: dict[str, list[np.ndarray]] = defaultdict(list)
    evidence = []
    with tempfile.TemporaryDirectory() as temp:
        audio = Path(temp) / "reference.wav"
        for record, source in tqdm(list(zip(records, provenance)), desc="Referenzen"):
            assert record.speaker is not None
            convert(record.path, audio, 16000)
            samples, rate = read_wave(audio)
            spans = backend.segments(samples)
            turns = backend.turns(samples, spans) if settings.segmentation_model else [
                (start, end, 0.0) for start, end in spans
            ]
            clips = []
            for start, end, overlap in turns:
                signal = samples[start:end]
                metrics = measurements(signal, rate)
                if (metrics["seconds"] < settings.min_seconds or metrics["rms_dbfs"] < settings.min_rms_dbfs
                        or metrics["clipped_fraction"] > settings.max_clipped_fraction
                        or overlap > settings.max_overlap_seconds):
                    continue
                if settings.event_model:
                    music, noise = backend.events(signal)
                    if music >= settings.max_music_score or noise >= settings.max_noise_score:
                        continue
                clips.append(unit(backend.embedding(signal)))
            if clips and all(float(first @ second) >= settings.min_reference_similarity
                             for index, first in enumerate(clips) for second in clips[index + 1:]):
                center = unit(np.mean(clips, axis=0))
                vectors[record.speaker].append(center)
                evidence.append(dict(source, segments=len(clips), embedding=center.tolist()))
    missing = sorted(name for name in {record.speaker for record in records}
                     if len(vectors[name]) < settings.min_reference_recordings)
    if missing:
        raise ValueError(f"Zu wenige geeignete Referenzaufnahmen für {', '.join(missing)}.")
    for name, items in vectors.items():
        if any(float(first @ second) < settings.min_reference_similarity
               for index, first in enumerate(items) for second in items[index + 1:]):
            raise ValueError(f"Die Referenzaufnahmen für {name} stimmen stimmlich nicht ausreichend überein.")
    payload = dict(identity, schema=2, reference_embeddings=evidence,
                   speakers={name: unit(np.mean(items, axis=0)).tolist()
                             for name, items in vectors.items()})
    revision = fingerprint(payload)
    with staging(output / revision) as folder:
        write_json(folder / "manifest.json", payload)
    return revision


def process_record(source: Path, key: str, cache: Path, settings: Settings,
                   backend: SpeechBackend, profiles: dict[str, np.ndarray], target_speaker: str,
                   media_key: str) -> Path:
    target = cache / key
    if (target / "manifest.json").is_file():
        return target
    media = cache.parent / "media" / media_key
    if not (media / "manifest.json").is_file():
        with staging(media) as folder:
            convert(source, folder / "original.wav", 16000)
            if settings.separate:
                imported = folder / "import.wav"
                convert(source, imported, 44100, channels=2)
                vocal = backend.vocal(imported, folder)
            else:
                vocal = source
            convert(vocal, folder / "clean.wav", settings.sample_rate, lufs=settings.target_lufs)
            convert(folder / "clean.wav", folder / "vad.wav", 16000)
            write_json(folder / "manifest.json", {"complete": True})
    speech, _ = read_wave(media / "vad.wav")
    original, _ = read_wave(media / "original.wav")
    clean, rate = read_wave(media / "clean.wav")
    spans = backend.segments(speech)
    turns = backend.turns(original, spans) if settings.segmentation_model else [
        (start, end, 0.0) for start, end in spans
    ]
    rows = []
    with staging(target) as folder:
        for start, end, overlap in tqdm(turns, desc="Segmente", leave=False):
            filename = f"{key[:20]}-{start}-{end}.wav"
            clip_cache = cache.parent / "transcripts" / key / f"{start}-{end}"
            clip = clean[round(start * rate / 16000):round(end * rate / 16000)]
            metrics = measurements(clip, rate)
            metrics["source_clipped_fraction"] = measurements(original[start:end], 16000)["clipped_fraction"]
            metrics["overlap_seconds"] = overlap
            reasons = []
            if not settings.min_seconds <= metrics["seconds"] <= settings.max_seconds:
                reasons.append("duration")
            if metrics["rms_dbfs"] < settings.min_rms_dbfs:
                reasons.append("level")
            if max(metrics["clipped_fraction"], metrics["source_clipped_fraction"]) > settings.max_clipped_fraction:
                reasons.append("clipping")
            if overlap > settings.max_overlap_seconds:
                reasons.append("overlap")
            if settings.event_model and end > start:
                music, noise = backend.events(speech[start:end])
                metrics.update(music_score=music, noise_score=noise)
                if music >= settings.max_music_score:
                    reasons.append("music")
                if noise >= settings.max_noise_score:
                    reasons.append("noise")
            row = dict(start=start / 16000, end=end / 16000, metrics=metrics, reasons=reasons,
                       file=filename)
            rows.append(row)
            write_wave(folder / filename, clip, rate)
            row["audio_sha256"] = digest(folder / filename)
            if end > start and speech[start:end].any():
                vector = unit(backend.embedding(speech[start:end]))
                speaker, score = identify(vector, profiles, settings)
                row.update(speaker=speaker, speaker_score=score,
                           speaker_scores={name: float(vector @ center) for name, center in profiles.items()})
            if row.get("speaker") is None:
                reasons.append("speaker")
            elif row["speaker"] != target_speaker:
                reasons.append("other_speaker")
            if HARD_REASONS.intersection(reasons) or "level" in reasons:
                continue
            if not (clip_cache / "manifest.json").is_file():
                with staging(clip_cache) as item:
                    write_wave(item / filename, clip, rate)
                    transcript = backend.transcribe(item / filename)
                    write_json(item / "manifest.json", asdict(transcript))
                    (item / filename).unlink()
            transcript = read_json(clip_cache / "manifest.json")
            transcript_text = " ".join(transcript["text"].split()).replace("|", ",")
            row.update(logprob=transcript["logprob"], no_speech=transcript["no_speech"])
            if not any(c.isalnum() for c in transcript_text):
                reasons.append("transcript")
                continue
            if transcript["logprob"] < settings.min_logprob or transcript["no_speech"] > settings.max_no_speech:
                reasons.append("transcript_confidence")
            if settings.require_complete_sentences and (
                not transcript_text[0].isupper() or transcript_text[-1] not in ".!?"
                or transcript_text.endswith("...") or len(transcript_text.split()) < 3
            ):
                reasons.append("incomplete_sentence")
            row.update(text=transcript_text)
        write_json(folder / "manifest.json", rows)
    return target


def dataset(records: list[Recording], settings: Settings, backend: SpeechBackend,
            profile_path: Path, speaker: str, name: str) -> Path:
    identifier(name)
    identifier(speaker)
    profile_data = read_json(profile_path / "manifest.json")
    profiles = {label: unit(np.asarray(value)) for label, value in profile_data["speakers"].items()}
    if speaker not in profiles:
        raise ValueError(f"Sprecherprofil fehlt: {speaker}")
    selected = inventory(records)
    workspace = Path(settings.workspace)
    identity = {"settings": asdict(settings), "software": versions(), "profile": fingerprint(profile_data),
                "models": {"whisper": model_files(settings.whisper_model),
                           "demucs": model_files(settings.demucs_repo) if settings.separate else {},
                           "segmentation": digest(Path(settings.segmentation_model)) if settings.segmentation_model else None,
                           "events": ({name: digest(Path(settings.event_model).with_name(name))
                                       for name in (Path(settings.event_model).name, "yamnet_class_map.csv")}
                                      if settings.event_model else None)},
                "speaker": speaker}
    manifest = dict(identity, sources=selected)
    media_identity = {key: getattr(settings, key) for key in
                      ("separate", "demucs_model", "device", "sample_rate", "target_lufs")}
    media_identity.update(software=identity["software"], demucs=identity["models"]["demucs"])
    analysis_identity = dict(identity)
    analysis_identity["settings"] = {key: value for key, value in identity["settings"].items()
                                     if key not in {"require_review", "duplicate_similarity"}}
    reports = []
    for record, source in tqdm(list(zip(records, selected)), desc="Aufnahmen"):
        chunk_dir = workspace / "cache" / "chunks" / fingerprint([__version__, source["sha256"], settings.chunk_seconds])
        if not (chunk_dir / "manifest.json").is_file():
            with staging(chunk_dir) as folder:
                parts = split_media(record.path, folder, settings.chunk_seconds)
                if not parts or not all(wave_duration(part) > 0 for part in parts):
                    raise ValueError(f"Keine verwertbare Audiospur in {record.path.name}.")
                write_json(folder / "manifest.json", [part.name for part in parts])
        parts = read_json(chunk_dir / "manifest.json")
        rows = []
        offset = 0.0
        for index, name_in_cache in enumerate(tqdm(parts, desc="Audio-Blöcke", leave=False)):
            part = chunk_dir / name_in_cache
            length = wave_duration(part)
            origin = source["sha256"] if len(parts) == 1 else [source["sha256"], settings.chunk_seconds, index]
            key = fingerprint([analysis_identity, origin])
            media_key = fingerprint([media_identity, origin])
            cache = process_record(part, key,
                                   workspace / "cache" / "segments", settings, backend, profiles, speaker, media_key)
            for row in read_json(cache / "manifest.json"):
                if ((index and row["start"] <= 0.16)
                        or (index < len(parts) - 1 and row["end"] >= length - 0.16)):
                    row["reasons"].append("chunk_edge")
                row["start"] += offset
                row["end"] += offset
                row["cache"] = key
                row["id"] = fingerprint([source["sha256"], row["start"], row["end"], row["audio_sha256"]])
                rows.append(row)
            offset += length
        reports.append(dict(source=source["sha256"], source_name=source["label"],
                            source_seconds=round(offset, 3), segments=rows))
    flag_duplicates(reports, workspace, settings.duplicate_similarity)
    return publish(workspace, name, manifest, reports)

