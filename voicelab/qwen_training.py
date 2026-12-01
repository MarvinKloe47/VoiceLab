"""Prepare reviewed single-speaker JSONL for Qwen, without tokenization or training."""

import json
import shutil
from pathlib import Path

from .package_runner import verify
from .qwen import Reference, reference_audio
from .storage import digest, fingerprint, staging, write_json


def prepare_qwen(package: Path, reference: Reference, output: Path) -> Path:
    manifest = verify(package)
    reference_audio(reference)
    identity = {"package_manifest_sha256": digest(package / "manifest.json"),
                "dataset": manifest["dataset"], "speaker": manifest["speaker"],
                "reference_sha256": digest(reference.path), "reference_rights": reference.rights}
    target = output / fingerprint(identity)
    if (target / "manifest.json").is_file():
        return target
    with staging(target) as folder:
        shutil.copyfile(reference.path, folder / "reference.wav")
        for split in ("train", "validation"):
            path = package / split
            destination = folder / split
            destination.mkdir()
            rows = []
            for line in (path / "metadata.csv").read_text(encoding="utf-8").splitlines():
                name, text = line.split("|", 1)
                if Path(name).name != name or not name.endswith(".wav") or not text.strip():
                    raise ValueError(f"Ungültiger Metadatensatz: {name}")
                shutil.copyfile(path / "wav" / name, destination / name)
                rows.append(dict(audio=f"./{split}/{name}", text=text, ref_audio="./reference.wav"))
            if not rows:
                raise ValueError(f"Der Split {split} ist leer.")
            (folder / f"{split}_raw.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        files = {path.relative_to(folder).as_posix(): digest(path)
                 for path in sorted(folder.rglob("*")) if path.is_file()}
        write_json(folder / "manifest.json", dict(identity, files=files))
    return target

