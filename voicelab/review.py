"""Persistent human decisions and immutable dataset publication."""

import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .audio import read_wave
from .quality import clip_quality, statistics, write_timeline
from .storage import fingerprint, identifier, read_json, staging, write_json

HARD_REASONS = {"duplicate", "other_speaker", "speaker", "clipping", "overlap", "duration", "chunk_edge"}


class Reviews:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("CREATE TABLE IF NOT EXISTS reviews (speaker TEXT, clip TEXT, decision TEXT, "
                   "rating INTEGER, note TEXT, PRIMARY KEY(speaker, clip))")
        db.execute("CREATE TABLE IF NOT EXISTS review_transcripts (speaker TEXT, clip TEXT, text TEXT, "
                   "PRIMARY KEY(speaker, clip))")
        return db

    def save(self, dataset: Path, clip: str, decision: str, rating: int | None, note: str,
             text: str | None = None) -> None:
        info = read_json(dataset / "manifest.json")
        rows = [row for report in read_json(dataset / "quality.json") for row in report["segments"]]
        row = next((row for row in rows if row.get("id") == clip), None)
        if row is None or decision not in {"approved", "rejected", "pending"}:
            raise ValueError("Unbekannter Clip oder ungültige Entscheidung.")
        if rating is not None and (int(rating) != rating or not 1 <= rating <= 5):
            raise ValueError("Bewertungen liegen zwischen 1 und 5.")
        with closing(self.connect()) as db, db:
            previous = db.execute("SELECT text FROM review_transcripts WHERE speaker = ? AND clip = ?",
                                  (info["speaker"], clip)).fetchone()
            corrected = (" ".join(text.replace("|", ",").split()) if text is not None
                         else previous[0] if previous else "")
            asr = row.get("asr_text", row.get("text")) or ""
            if corrected == asr:
                corrected = ""
            usable = corrected or asr
            if decision == "approved" and (HARD_REASONS.intersection(row["reasons"])
                                            or not any(char.isalnum() for char in usable)):
                raise ValueError("Dieser Clip hat einen Sperrgrund oder kein verwendbares Transkript.")
            db.execute("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?)",
                       (info["speaker"], clip, decision, rating, note.strip()))
            if corrected:
                db.execute("INSERT OR REPLACE INTO review_transcripts VALUES (?, ?, ?)",
                           (info["speaker"], clip, corrected))
            else:
                db.execute("DELETE FROM review_transcripts WHERE speaker = ? AND clip = ?",
                           (info["speaker"], clip))

    def snapshot(self, speaker: str, clips: set[str]) -> dict[str, dict]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT r.clip, r.decision, r.rating, r.note, t.text FROM reviews r "
                              "LEFT JOIN review_transcripts t USING (speaker, clip) WHERE r.speaker = ?", (speaker,))
            return {clip: dict(decision=decision, rating=rating, note=note, **({"text": text} if text else {}))
                    for clip, decision, rating, note, text in rows if clip in clips}


def candidate_path(workspace: Path, row: dict) -> Path:
    key = row["cache"]
    name = row["file"]
    if not re.fullmatch(r"[a-f0-9]{64}", key) or not re.fullmatch(r"[a-f0-9]{20}-\d+-\d+\.wav", name):
        raise ValueError("Ungültiger Clip-Pfad.")
    return workspace / "cache" / "segments" / key / name


def envelope(path: Path) -> np.ndarray:
    samples, rate = read_wave(path)
    width = rate // 100
    frames = samples[:len(samples) // width * width].astype(np.float32).reshape(-1, width)
    if len(frames) < 10:
        return np.array([])
    power = np.log(np.maximum(np.mean(frames ** 2, axis=1), 16))
    return power


def near_duplicate(first: np.ndarray, second: np.ndarray, threshold: float) -> bool:
    if min(len(first), len(second)) < 10 or abs(len(first) - len(second)) > 12:
        return False
    for shift in range(-8, 9, 2):
        a, b = first[max(shift, 0):], second[max(-shift, 0):]
        size = min(len(a), len(b))
        a, b = a[:size] - a[:size].mean(), b[:size] - b[:size].mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator > 0 and float(a @ b / denominator) >= threshold:
            return True
    return False


def flag_duplicates(reports: list[dict], workspace: Path, threshold: float) -> None:
    seen: dict[str, str] = {}
    similar: dict[str, list[tuple[str, np.ndarray]]] = {}
    eligible = [row for report in reports for row in report["segments"]
                if not HARD_REASONS.intersection(row["reasons"]) and row.get("text")]
    eligible.sort(key=lambda row: (len(row["reasons"]), -(clip_quality(row)["score"] or 0), row["id"]))
    for row in eligible:
        text = " ".join(re.findall(r"\w+", row["text"].casefold()))
        group = similar.setdefault(text, [])
        shape = envelope(candidate_path(workspace, row))
        duplicate = seen.get(row["audio_sha256"]) or next(
            (clip for clip, other in group if near_duplicate(shape, other, threshold)), None
        )
        if duplicate:
            row["reasons"].append("duplicate")
            row["duplicate_of"] = duplicate
        else:
            seen[row["audio_sha256"]] = row["id"]
            group.append((row["id"], shape))


def publish(workspace: Path, name: str, identity: dict, reports: list[dict]) -> Path:
    rows = [row for report in reports for row in report["segments"]]
    decisions = Reviews(workspace / "reviews.sqlite3").snapshot(identity["speaker"], {row["id"] for row in rows})
    revision = fingerprint([3, identity, decisions])
    target = workspace / "datasets" / identifier(name) / revision
    if (target / "manifest.json").is_file():
        return target
    lines = []
    with staging(target) as folder:
        audio = folder / "wav"
        audio.mkdir()
        for row in rows:
            review = decisions.get(row["id"])
            row["review"] = review
            manual = review["decision"] if review else None
            row["asr_text"] = row.get("asr_text", row.get("text"))
            row["text"] = (review or {}).get("text") or row["asr_text"]
            automatic = not row["reasons"] and bool(row.get("text"))
            approve = manual == "approved" and not HARD_REASONS.intersection(row["reasons"]) and row.get("text")
            if approve:
                status, reason = "accepted", "manual_approval"
            elif manual == "rejected":
                status, reason = "rejected", "manual_rejection"
            elif not automatic:
                status, reason = "rejected", "quality_filter"
            elif manual == "pending" or identity["settings"].get("require_review", False):
                status, reason = "pending", "manual_review_required"
            else:
                status, reason = "accepted", "automatic_acceptance"
            row.update(status=status, status_reason=reason, quality=clip_quality(row))
            if status == "accepted":
                shutil.copyfile(candidate_path(workspace, row), audio / row["file"])
                lines.append(f"{row['file']}|{row['text']}\n")
        (folder / "metadata.csv").write_text("".join(lines), encoding="utf-8")
        write_json(folder / "quality.json", reports)
        write_timeline(folder / "timeline.tsv", reports)
        durations = statistics(rows)
        counts = {status: sum(row["status"] == status for row in rows)
                  for status in ("accepted", "rejected", "pending")}
        write_json(folder / "manifest.json", dict(identity, revision=revision, clips=len(lines),
                                                   counts=counts, durations=durations, dataset_name=name))
    return target


def republish(workspace: Path, dataset: Path) -> Path:
    info = read_json(dataset / "manifest.json")
    name = info.pop("dataset_name")
    for key in ("revision", "clips", "counts"):
        info.pop(key)
    info.pop("durations", None)
    return publish(workspace, name, info, read_json(dataset / "quality.json"))

