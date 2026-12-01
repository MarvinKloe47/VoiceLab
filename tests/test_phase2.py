from pathlib import Path

import numpy as np
import pytest

from voicelab.analysis_models import Turns
from voicelab.audio import write_wave
from voicelab.review import Reviews, flag_duplicates, near_duplicate, publish, republish
from voicelab.storage import read_json
from voicelab.ui import import_files


def test_turns_and_sustained_overlap():
    detector = object.__new__(Turns)
    detector.threshold = 0.5
    scores = np.eye(7)[[1] * 15 + [4] * 12 + [2] * 15]
    detector.frames = lambda audio: iter([(0, 16000, 500 + np.arange(len(scores)) * 270, scores)])
    spans = detector.analyze(np.zeros(16000), [(0, 15000)])
    assert len(spans) == 2
    assert spans[0][2] == pytest.approx(12 * 270 / 16000)
    assert spans[1][2] == 0


def test_reviews_duplicates_and_immutable_export(tmp_path):
    key = "a" * 64
    cache = tmp_path / "cache" / "segments" / key
    cache.mkdir(parents=True)
    signal = (np.sin(np.arange(24000) / 10) * 6000).astype(np.int16)
    rows = []
    for count, reason in enumerate([[], [], ["overlap"]]):
        name = f"{key[:20]}-{count}-{count + 100}.wav"
        write_wave(cache / name, signal, 16000)
        rows.append(dict(id=str(count), file=name, cache=key, text="Guten Abend.",
                         audio_sha256="same", reasons=reason, speaker_score=.95 - count / 10, logprob=-.1))
    reports = [dict(source="test", segments=rows)]
    flag_duplicates(reports, tmp_path, .985)
    assert rows[1]["reasons"] == ["duplicate"]
    assert rows[1]["duplicate_of"] == "0"
    initial = publish(tmp_path, "jarvis", {"speaker": "jarvis", "settings": {"require_review": True}}, reports)
    assert read_json(initial / "manifest.json")["counts"] == {"accepted": 0, "rejected": 2, "pending": 1}
    db = Reviews(tmp_path / "reviews.sqlite3")
    for clip in ("1", "2"):
        with pytest.raises(ValueError, match="Sperrgrund"):
            db.save(initial, clip, "approved", 5, "")
    db.save(initial, "0", "approved", 5, "klar")
    accepted = republish(tmp_path, initial)
    assert read_json(accepted / "manifest.json")["clips"] == 1
    assert read_json(initial / "manifest.json")["clips"] == 0
    db.save(accepted, "0", "rejected", 2, "neu geprüft")
    rejected = republish(tmp_path, accepted)
    assert read_json(rejected / "manifest.json")["counts"]["rejected"] == 3
    assert not (rejected / "metadata.csv").read_text()
    rng = np.random.default_rng(1)
    waveform = rng.normal(size=200)
    assert near_duplicate(np.r_[0, 0, waveform * 1.1], waveform, .985)
    assert not near_duplicate(waveform, rng.normal(size=200), .985)


def test_ui_import_checks_rights_and_remembers_files(tmp_path):
    path = tmp_path / "given.wav"
    path.write_bytes(b"local fixture")
    with pytest.raises(ValueError, match="Rechtebeleg"):
        import_files(tmp_path, [str(path)], "Beleg", False, "speaker")
    saved = import_files(tmp_path, [str(path)], "Beleg", True, "speaker")[0]
    assert saved.path.read_bytes() == path.read_bytes()
    with pytest.raises(ValueError, match="abweichender"):
        import_files(tmp_path, [str(path)], "Beleg", True, "other")


def test_gpu_plan_detects_changed_wavs(tmp_path):
    import sys

    from voicelab.storage import write_json
    from voicelab.tts import training_plan, verify_plan

    dataset = tmp_path / "dataset"
    (dataset / "wav").mkdir(parents=True)
    checkpoint = tmp_path / "base.ckpt"
    checkpoint.write_bytes(b"test")
    rows = []
    for i in range(3):
        name = f"{i}.wav"
        write_wave(dataset / "wav" / name, np.zeros(160), 22050)
        rows.append(dict(source=str(i), segments=[dict(file=name, status="accepted")]))
    (dataset / "metadata.csv").write_text("0.wav|Eins.\n1.wav|Zwei.\n2.wav|Drei.\n")
    write_json(dataset / "quality.json", rows)
    write_json(dataset / "manifest.json", dict(revision="test", clips=3, speaker="jarvis",
                                               settings={"sample_rate": 22050}))
    plan = training_plan(Path(sys.executable), dataset, checkpoint, tmp_path / "plans", 1, 1)
    assert len((plan / "holdout.csv").read_text().splitlines()) == 1
    assert len((plan / "train.csv").read_text().splitlines()) == 2
    verify_plan(plan)
    (dataset / "wav" / "0.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weicht"):
        verify_plan(plan)

