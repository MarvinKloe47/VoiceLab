"""Explainable clip ranking and recording-duration statistics."""

import csv
import re
from difflib import SequenceMatcher
from pathlib import Path


def clip_quality(row: dict) -> dict:
    metrics = row.get("metrics", {})
    speaker = row.get("speaker_score")
    pronunciation = row.get("logprob")
    noise = [metrics[key] for key in ("music_score", "noise_score") if key in metrics]

    def clamp(value: float) -> float:
        return max(0.0, min(1.0, value))

    components = {
        "speaker_similarity": clamp(speaker) if speaker is not None else None,
        "asr_intelligibility": (clamp(1 + pronunciation / 2) * (1 - clamp(row.get("no_speech") or 0))
                                if pronunciation is not None else None),
        "cleanliness": 1 - max(noise) if noise else None,
        "recording_quality": (
            clamp((metrics["rms_dbfs"] + 48) / 24)
            * (1 - clamp(100 * max(metrics.get("clipped_fraction", 0), metrics.get("source_clipped_fraction", 0))))
            if "rms_dbfs" in metrics else None),
    }
    weights = (0.35, 0.30, 0.20, 0.15)
    available = [(value, weight) for value, weight in zip(components.values(), weights) if value is not None]
    score = 100 * sum(value * weight for value, weight in available) / sum(weight for _, weight in available) if available else None
    agreement = None
    correction = (row.get("review") or {}).get("text")
    if correction and row.get("asr_text"):
        expected = re.findall(r"\w+", correction.casefold())
        observed = re.findall(r"\w+", row["asr_text"].casefold())
        agreement = round(SequenceMatcher(None, expected, observed, autojunk=False).ratio(), 3)
    return {"score": round(score, 2) if score is not None else None, "components": components,
            "review_transcript_agreement": agreement}


def ordered(rows: list[dict]) -> list[dict]:
    def order(row: dict) -> tuple:
        score = (row.get("quality") or clip_quality(row))["score"]
        review_rating = (row.get("review") or {}).get("rating")
        return (row.get("status") == "rejected", -(score if score is not None else -1),
                -(review_rating or 0), row.get("id", ""))
    return sorted(rows, key=order)


def statistics(rows: list[dict]) -> dict:
    result = {}
    for status in ("accepted", "pending", "rejected"):
        selected = [row for row in rows if row.get("status") == status]
        seconds = sum(row.get("metrics", {}).get("seconds", max(0, row.get("end", 0) - row.get("start", 0)))
                      for row in selected)
        result[status] = {"clips": len(selected), "seconds": round(seconds, 3)}
    return result


def write_timeline(path: Path, reports: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["source_sha256", "source_name", "start_seconds", "end_seconds", "clip_id", "speaker",
                         "status", "quality_score", "reasons", "text"])
        for report in reports:
            for row in report["segments"]:
                writer.writerow([report["source"], report.get("source_name"), row.get("start"), row.get("end"), row["id"],
                                 row.get("speaker"), row["status"], row["quality"]["score"],
                                 ",".join(row["reasons"]), row.get("text")])

