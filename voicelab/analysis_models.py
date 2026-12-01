"""CPU inference for local speaker turns, overlap and acoustic events."""

import csv
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path

import numpy as np

RATE = 16000
WINDOW = 10 * RATE
STRIDE = 8 * RATE
FRAME = 270


def session(path: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


class Turns:
    def __init__(self, path: str, overlap_threshold: float):
        self.model = session(path)
        self.threshold = overlap_threshold

    def frames(self, samples: np.ndarray) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        for offset in range(0, len(samples), STRIDE):
            origin = offset - RATE
            start, end = max(0, origin), min(len(samples), origin + WINDOW)
            audio = np.zeros(WINDOW, dtype=np.float32)
            audio[start - origin:end - origin] = samples[start:end].astype(np.float32) / 32768
            scores = self.model.run(None, {self.model.get_inputs()[0].name: audio[None, None, :]})[0][0]
            if scores.shape != (589, 7):
                raise ValueError("Erwartet wird ein Pyannote-Segmentation-3.0-Modell mit sieben Powerset-Klassen.")
            posterior = np.exp(scores - scores.max(axis=1, keepdims=True))
            posterior /= posterior.sum(axis=1, keepdims=True)
            centers = origin + 495 + np.arange(len(scores)) * FRAME
            keep = (centers >= 0) & (centers < len(samples))
            yield offset, min(offset + STRIDE, len(samples)), centers[keep], posterior[keep]

    def analyze(self, audio: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int, float]]:
        """Split Silero spans at sustained speaker changes, retaining overlap for QA."""
        if not spans:
            return []
        cuts: list[int] = []
        centers_all, overlap_all = [], []
        for offset, end, centers, posterior in self.frames(audio):
            owned = (centers >= offset) & (centers < end)
            centers_all.extend(centers[owned].tolist())
            overlap_all.extend(posterior[owned, 4:].sum(axis=1).tolist())
            labels = posterior.argmax(axis=1)
            runs = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
            previous = None
            for left, right in zip(runs[:-1], runs[1:]):
                label = labels[left]
                if right - left < 10 or not 1 <= label <= 3:
                    continue
                boundary = int(centers[left] - FRAME // 2)
                if previous is not None and previous != label and offset <= boundary < end:
                    if not cuts or boundary - cuts[-1] >= RATE // 3:
                        cuts.append(boundary)
                previous = label
        positions = np.asarray(centers_all)
        overlaps = np.asarray(overlap_all)
        candidate_cuts = np.asarray(cuts)
        result = []
        for start, end in spans:
            splits = candidate_cuts[(candidate_cuts > start + RATE // 3) & (candidate_cuts < end - RATE // 3)]
            edges = [start, *splits.tolist(), end]
            for left, right in zip(edges, edges[1:]):
                lo, hi = np.searchsorted(positions, [left, right])
                values = overlaps[lo:hi]
                longest = 0
                run = 0
                for above in values >= self.threshold:
                    run = run + 1 if above else 0
                    longest = max(longest, run)
                result.append((left, right, longest * FRAME / RATE))
        return result


class Events:
    def __init__(self, path: str):
        self.path = Path(path)

    @cached_property
    def model(self):
        return session(str(self.path))

    @cached_property
    def classes(self) -> dict[str, int]:
        with self.path.with_name("yamnet_class_map.csv").open(encoding="utf-8", newline="") as stream:
            return {row["display_name"]: int(row["index"]) for row in csv.DictReader(stream)}

    def scores(self, samples: np.ndarray) -> tuple[float, float]:
        signal = samples.astype(np.float32) / 32768
        scores = self.model.run(["output_0"], {"waveform": signal})[0]
        music_names = ("Music", "Musical instrument", "Singing")
        noise_names = ("Noise", "White noise", "Pink noise", "Wind", "Vehicle", "Static",
                       "Engine", "Crowd", "Tools", "Noise pollution")
        def peak(names: tuple[str, ...]) -> float:
            indices = [self.classes[label] for label in names if label in self.classes]
            if not indices:
                raise ValueError("Ungültige YAMNet-Klassenliste.")
            return float(np.max(scores[:, indices]))
        return peak(music_names), peak(noise_names)

