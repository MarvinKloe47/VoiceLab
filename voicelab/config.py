from dataclasses import dataclass
from pathlib import Path

import yaml

from .storage import identifier


@dataclass(frozen=True)
class Settings:
    workspace: str = "work"
    device: str = "auto"
    separate: bool = True
    demucs_repo: str = "models/demucs"
    demucs_model: str = "htdemucs"
    whisper_model: str = "models/whisper-small"
    whisper_device: str = "cpu"
    target_lufs: float = -23
    sample_rate: int = 22050
    min_seconds: float = 2
    max_seconds: float = 12
    min_rms_dbfs: float = -38
    max_clipped_fraction: float = 0.001
    min_speaker_score: float = 0.75
    speaker_margin: float = 0.08
    min_logprob: float = -0.8
    max_no_speech: float = 0.5
    segmentation_model: str = ""
    event_model: str = ""
    overlap_probability: float = 0.55
    max_overlap_seconds: float = 0.16
    max_music_score: float = 0.55
    max_noise_score: float = 0.50
    min_reference_recordings: int = 1
    min_reference_similarity: float = 0.65
    require_complete_sentences: bool = False
    require_review: bool = False
    duplicate_similarity: float = 0.985
    chunk_seconds: int = 300
    espeak_executable: str = ""

    @classmethod
    def load(cls, path: Path) -> "Settings":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("Die Konfiguration muss eine YAML-Zuordnung sein.")
        defaults = cls()
        for key in ("workspace", "demucs_repo", "whisper_model"):
            raw[key] = str((path.parent / raw.get(key, getattr(defaults, key))).resolve())
        for key in ("segmentation_model", "event_model", "espeak_executable"):
            if raw.get(key):
                raw[key] = str((path.parent / raw[key]).resolve())
        settings = cls(**raw)
        if settings.device not in ("auto", "cpu", "cuda") or settings.whisper_device not in ("cpu", "cuda"):
            raise ValueError("Ungültige Geräteauswahl.")
        if not 0 < settings.min_seconds < settings.max_seconds <= 30:
            raise ValueError("Ungültige Segmentdauer.")
        if not 8000 <= settings.sample_rate <= 48000 or not -70 <= settings.target_lufs <= -5:
            raise ValueError("Ungültige Abtastrate oder Ziellautheit.")
        if not all(0 <= x <= 1 for x in (settings.min_speaker_score, settings.speaker_margin,
                                        settings.max_no_speech, settings.max_clipped_fraction,
                                        settings.overlap_probability, settings.max_music_score,
                                        settings.max_noise_score, settings.min_reference_similarity,
                                        settings.duplicate_similarity)):
            raise ValueError("Ungültiger Qualitätsschwellenwert.")
        if settings.min_reference_recordings < 1 or not 0 <= settings.max_overlap_seconds <= settings.max_seconds:
            raise ValueError("Ungültige Mindestanzahl an Referenzen oder Überlappungsdauer.")
        if not isinstance(settings.chunk_seconds, int) or settings.chunk_seconds < 30:
            raise ValueError("Audio-Blöcke müssen mindestens 30 Sekunden lang sein.")
        identifier(settings.demucs_model)
        return settings


@dataclass(frozen=True)
class Recording:
    path: Path
    rights: str
    speaker: str | None
    session: str | None = None
    label: str | None = None


def recordings(path: Path, *, references: bool) -> list[Recording]:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, list) or not content:
        raise ValueError("Das Aufnahmemanifest muss eine nichtleere YAML-Liste sein.")
    result = []
    for entry in content:
        if (not isinstance(entry, dict) or entry.get("training_allowed") is not True
                or not isinstance(entry.get("rights"), str) or not entry["rights"].strip()):
            raise ValueError("Für jede Aufnahme sind Freigabe und Rechtebeleg erforderlich.")
        speaker = identifier(entry["speaker"]) if references else None
        audio = (path.parent / entry["path"]).resolve(strict=True)
        if not audio.is_file():
            raise ValueError(f"Keine Audiodatei: {audio}")
        session = identifier(entry["session"]) if "session" in entry else None
        result.append(Recording(audio, entry["rights"].strip(), speaker, session))
    return result

