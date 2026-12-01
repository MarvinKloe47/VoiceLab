"""Publish a portable, reviewed corpus with a source-disjoint evaluation set."""

import shutil
import wave
from collections import defaultdict
from pathlib import Path

from . import __version__
from .package_runner import verify
from .phonetics import coverage, phonemizer, phonemizer_identity
from .storage import digest, fingerprint, read_json, staging, write_json
from .tts import corpus_files


def validation_groups(groups: dict[str, list[dict]], fraction: float, seed: int) -> set[str]:
    if len(groups) < 2:
        raise ValueError("Für die Validierung sind mindestens zwei unabhängige Quellen oder Sitzungen nötig.")
    durations = {name: sum(row["seconds"] for row in rows) for name, rows in groups.items()}
    ordered = sorted(groups, key=lambda group: fingerprint([seed, group]))
    target = sum(durations.values()) * fraction
    first = min(ordered, key=lambda group: abs(durations[group] - target))
    total = durations[first]
    chosen = {first}
    for name in ordered:
        if name not in chosen and len(chosen) < len(groups) - 1 and abs(total + durations[name] - target) < abs(total - target):
            chosen.add(name)
            total += durations[name]
    return chosen


def export_package(dataset: Path, output: Path, checkpoint: Path, checkpoint_rights: str,
                   lock: Path, prompts: Path, espeak: Path | None, fraction: float,
                   seed: int, epochs: int, batch_size: int) -> Path:
    if not 0 < fraction < 0.5 or seed < 0 or epochs < 1 or batch_size < 1:
        raise ValueError("Ungültiger Validierungsanteil, Seed, Epochen- oder Batchwert.")
    if not checkpoint_rights.strip() or checkpoint.suffix != ".ckpt":
        raise ValueError("Ein kompatibler .ckpt-Checkpoint mit dokumentierter Nutzungsfreigabe ist erforderlich.")
    if not lock.read_text(encoding="utf-8").strip():
        raise ValueError("Der Paket-Lock ist leer.")
    info = read_json(dataset / "manifest.json")
    if info["settings"]["sample_rate"] != 22050:
        raise ValueError("Das Piper-Trainingspaket benötigt 22.050 Hz.")
    sources = {source["sha256"]: source for source in info["sources"]}
    groups: dict[str, list[dict]] = defaultdict(list)
    files = corpus_files(dataset)
    names = {path.removeprefix("wav/") for path in files if path.startswith("wav/")}
    by_name = dict(line.split("|", 1) for line in (dataset / "metadata.csv").read_text(encoding="utf-8").splitlines())
    material = {}
    for report in read_json(dataset / "quality.json"):
        source = sources[report["source"]]
        group = f"session:{source['session']}" if source.get("session") else f"source:{source['sha256']}"
        for row in report["segments"]:
            if row["status"] != "accepted":
                continue
            if (row.get("review") or {}).get("decision") != "approved" or not source["rights"].strip():
                raise ValueError("Alle exportierten Clips benötigen manuelle Freigabe und einen Rechtebeleg.")
            name = row["file"]
            if name in material or name not in names or files[f"wav/{name}"] != row["audio_sha256"]:
                raise ValueError(f"Clip oder Prüfsumme passt nicht zum Qualitätsbericht: {name}")
            if by_name[name] != row["text"]:
                raise ValueError(f"Transkript weicht von der freigegebenen Fassung ab: {name}")
            wav = dataset / "wav" / name
            with wave.open(str(wav), "rb") as stream:
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (22050, 1, 2):
                    raise ValueError(f"PCM16 mono mit 22.050 Hz erwartet: {name}")
                seconds = stream.getnframes() / stream.getframerate()
            material[name] = dict(file=name, source=source["sha256"], session=source.get("session"),
                                  rights=source["rights"], seconds=seconds,
                                  start=row["start"], end=row["end"], review=row["review"],
                                  quality=row.get("quality"))
            groups[group].append(material[name])
    if set(material) != names or len(material) != info["clips"]:
        raise ValueError("Qualitätsbericht und Datensatz stimmen nicht überein.")
    if len({files[f"wav/{name}"] for name in names}) != len(names):
        raise ValueError("Das Trainingspaket enthält identische Clips. Bitte die Duplikate im Review ablehnen.")
    validation = validation_groups(groups, fraction, seed)
    repo_runner = Path(__file__).with_name("package_runner.py")
    identity = dict(schema=1, voicelab_version=__version__, dataset=info["revision"], speaker=info["speaker"],
                    seed=seed, validation_fraction=fraction, epochs=epochs, batch_size=batch_size,
                    validation_groups=sorted(validation), dataset_files=files,
                    checkpoint_sha256=digest(checkpoint), checkpoint_rights=checkpoint_rights.strip(),
                    profile=info.get("profile"), lock_sha256=digest(lock), script_sha256=digest(prompts),
                    phonemizer=phonemizer_identity(phonemizer(espeak)), runner_sha256=digest(repo_runner))
    target = output / fingerprint(identity)
    if (target / "manifest.json").is_file():
        verify(target)
        return target
    with staging(target) as folder:
        shutil.copyfile(repo_runner, folder / "run_piper.py")
        shutil.copyfile(checkpoint, folder / "base.ckpt")
        shutil.copyfile(lock, folder / "requirements.lock")
        shutil.copyfile(prompts, folder / "phonetic-prompts.txt")
        split_stats = {}
        for split in ("train", "validation"):
            path = folder / split
            audio = path / "wav"
            audio.mkdir(parents=True)
            rows = sorted((row for group, items in groups.items()
                           if (group in validation) == (split == "validation") for row in items),
                          key=lambda row: row["file"])
            for row in rows:
                shutil.copyfile(dataset / "wav" / row["file"], audio / row["file"])
            metadata = path / "metadata.csv"
            metadata.write_text("".join(f"{row['file']}|{by_name[row['file']]}\n" for row in rows), encoding="utf-8")
            write_json(path / "provenance.json", rows)
            write_json(path / "phonetics.json", coverage(metadata, prompts, espeak))
            split_stats[split] = {"clips": len(rows), "seconds": round(sum(row["seconds"] for row in rows), 3)}
        (folder / "README.txt").write_text(
            "JARVIS Voice Lab • Piper 22.050 Hz\n"
            "Die Trainingsumgebung mit requirements.lock und kompatiblem CUDA-PyTorch einrichten.\n"
            "python run_piper.py verifiziert die Paketdateien.\n"
            "python run_piper.py --gpu prüft den Paket-Lock und eine CUDA-Tensoroperation.\n"
            "python run_piper.py --train startet ausdrücklich Piper-Training.\n"
            "validation/ ist eine externe Hör- und Evaluationsmenge. Piper bildet intern\n"
            "einen Entwicklungs-Split ausschließlich aus train/.\n", encoding="utf-8")
        hashes = {path.relative_to(folder).as_posix(): digest(path)
                  for path in sorted(folder.rglob("*")) if path.is_file()}
        write_json(folder / "manifest.json", dict(identity, splits=split_stats, files=hashes))
    return target

