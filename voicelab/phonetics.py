"""Measure German phone and phone-sequence coverage against a recording script."""

import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from .storage import digest


def phonemizer(executable: Path | None) -> list[str]:
    resolved = executable or shutil.which("espeak-ng")
    if not resolved:
        raise FileNotFoundError("Für die Lautanalyse wird espeak-ng benötigt.")
    path = Path(resolved).resolve(strict=True)
    args = [str(path)]
    if (path.parent / "espeak-ng-data").is_dir():
        args.append(f"--path={path.parent}")
    return args


def phones(args: list[str], text: str) -> list[list[str]]:
    if not text.strip():
        return []
    result = subprocess.run([*args, "-q", "-b", "1", "-v", "de", "--ipa=1", "--sep=|", "--stdin"],
                            input=text.encode("utf-8"), capture_output=True, check=True)
    clean = unicodedata.normalize("NFC", result.stdout.decode("utf-8")).translate(
        str.maketrans("", "", "ˈˌ\u200d"))
    groups = []
    for word in clean.split():
        tokens = [token for token in word.strip("|").split("|") if re.search(r"[^\W\d_]", token)]
        if tokens:
            groups.append(tokens)
    return groups


def phonemizer_identity(args: list[str]) -> dict[str, str]:
    path = Path(args[0])
    data = path.parent / "espeak-ng-data"
    return {"executable": digest(path), **{name: digest(data / name)
            for name in ("de_dict", "phondata", "phonindex", "phontab") if (data / name).is_file()}}


def combinations(groups: list[list[str]], size: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(group[index:index + size]) for group in groups
                   for index in range(len(group) - size + 1))


def coverage(metadata: Path, prompts: Path, executable: Path | None = None) -> dict:
    args = phonemizer(executable)
    lines = metadata.read_text(encoding="utf-8").splitlines()
    # Full stops separate entries even when their original transcription has no punctuation.
    transcript = "\n".join(line.split("|", 1)[1].rstrip() + "." for line in lines)
    observed = phones(args, transcript)
    script = [line.strip() for line in prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not script:
        raise ValueError("Das phonetische Referenzskript ist leer.")
    reference = [(line, phones(args, line)) for line in script]
    result = {}
    suggestions: Counter[str] = Counter()
    for size in (1, 2, 3):
        counts = combinations(observed, size)
        expected = set().union(*(combinations(group, size) for _, group in reference))
        missing = expected - counts.keys()
        if not expected:
            continue
        result[str(size)] = {"expected": len(expected), "covered": len(expected) - len(missing),
                             "missing": [" ".join(phoneset) for phoneset in sorted(missing)],
                             "counts": {" ".join(k): count for k, count in sorted(counts.items())}}
        for line, group in reference:
            suggestions[line] += len(missing.intersection(combinations(group, size)))
    return {"tool": "eSpeak NG", "tool_hashes": phonemizer_identity(args), "language": "de", "clips": len(lines),
            "ngrams": result, "recording_suggestions": [{"text": line, "missing_combinations": count}
                                                        for line, count in suggestions.most_common() if count]}

