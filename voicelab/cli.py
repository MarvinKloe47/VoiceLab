"""Command-line interface for the standalone Voice Lab."""

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from .backends import LocalSpeech, device_for
from .config import Settings, recordings
from .pipeline import dataset, model_files, profile, versions
from .phonetics import coverage
from .quality import statistics
from .review import Reviews, republish
from .storage import digest, fingerprint, read_json, write_json
from .training_package import export_package
from .qwen import Qwen, reference_from_manifest, runtime
from .qwen_training import prepare_qwen
from .tts import Espeak, MMS, Piper, Synthesizer, compare, export, training_plan, verify_plan


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="voicelab")
    root.add_argument("--config", type=Path, default=Path("config/lab.yaml"))
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Lokale Laufzeit und Modellpfade prüfen")
    refs = commands.add_parser("profile", help="Sprecherprofile aus Referenzen erstellen")
    refs.add_argument("manifest", type=Path)
    corpus = commands.add_parser("dataset", help="Piper-Datensatz exportieren")
    corpus.add_argument("manifest", type=Path)
    corpus.add_argument("profile", type=Path)
    corpus.add_argument("speaker")
    corpus.add_argument("--name", default="jarvis")
    plan = commands.add_parser("train-plan", help="Piper-Aufruf für den Trainingsrechner erzeugen")
    plan.add_argument("dataset", type=Path)
    plan.add_argument("checkpoint", type=Path)
    plan.add_argument("--epochs", type=int, required=True)
    plan.add_argument("--batch-size", type=int, default=16)
    plan.add_argument("--environment-lock", type=Path)
    verify = commands.add_parser("verify-plan", help="Trainingsdateien und optional CUDA prüfen")
    verify.add_argument("plan", type=Path)
    verify.add_argument("--gpu", action="store_true")
    ui = commands.add_parser("ui", help="Gradio lokal öffnen")
    ui.add_argument("--port", type=int, default=7860)
    review = commands.add_parser("review", help="Clip bewerten und Datensatzrevision aktualisieren")
    review.add_argument("dataset", type=Path)
    review.add_argument("clip")
    review.add_argument("decision", choices=("approved", "rejected", "pending"))
    review.add_argument("--rating", type=int)
    review.add_argument("--note", default="")
    review.add_argument("--text", help="Beim Anhören geprüftes oder korrigiertes Transkript")
    analyze = commands.add_parser("analyze", help="Nutzbare Dauer und deutsche Lautabdeckung berechnen")
    analyze.add_argument("dataset", type=Path)
    analyze.add_argument("--prompts", type=Path, default=Path("config/phonetic-prompts.txt"))
    analyze.add_argument("--espeak", type=Path)
    package = commands.add_parser("package", help="Transportierbares GPU-Paket mit separater Validierung exportieren")
    package.add_argument("dataset", type=Path)
    package.add_argument("checkpoint", type=Path)
    package.add_argument("--checkpoint-rights", required=True)
    package.add_argument("--environment-lock", type=Path, required=True)
    package.add_argument("--prompts", type=Path, default=Path("config/phonetic-prompts.txt"))
    package.add_argument("--espeak", type=Path)
    package.add_argument("--validation-fraction", type=float, default=0.15)
    package.add_argument("--seed", type=int, default=42)
    package.add_argument("--epochs", type=int, required=True)
    package.add_argument("--batch-size", type=int, default=16)
    onnx = commands.add_parser("export-onnx", help="Piper-Checkpoint exportieren und testen")
    onnx.add_argument("checkpoint", type=Path)
    onnx.add_argument("voice_config", type=Path)
    onnx.add_argument("--training", type=Path)
    synth = commands.add_parser("speak", help="Text mit einem lokalen Piper-Modell sprechen")
    synth.add_argument("model", type=Path)
    synth.add_argument("text")
    synth.add_argument("output", type=Path)
    bench = commands.add_parser("compare", help="Modelle mit derselben deutschen Satzliste bewerten")
    bench.add_argument("prompts", type=Path)
    bench.add_argument("models", type=Path, nargs="+")
    bench.add_argument("--mms-model", type=Path)
    bench.add_argument("--espeak", type=Path, help="Pfad zum lokalen espeak-ng-Programm")
    probe = commands.add_parser("qwen-doctor", help="PyTorch, CUDA und Blackwell-Kernel prüfen")
    probe.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    clone = commands.add_parser("qwen-speak", help="Deutsch mit einer freigegebenen Qwen-Referenz synthetisieren")
    clone.add_argument("qwen_model", type=Path)
    clone.add_argument("references", type=Path)
    clone.add_argument("reference")
    clone.add_argument("text")
    clone.add_argument("output", type=Path)
    clone.add_argument("--speed", type=float, default=1.0, help="Tempo per nachgelagertem Zeitstretch")
    listen = commands.add_parser("listening-test", help="Piper und Qwen mit demselben Text vergleichen")
    listen.add_argument("piper_model", type=Path)
    listen.add_argument("qwen_model", type=Path)
    listen.add_argument("references", type=Path)
    listen.add_argument("reference")
    listen.add_argument("--script", type=Path, default=Path("config/hoertest.yaml"))
    listen.add_argument("--limit", type=int)
    listen.add_argument("--allow-cpu-suite", action="store_true")
    prepare = commands.add_parser("qwen-prepare", help="Freigegebenes Trainingspaket als Qwen-JSONL vorbereiten")
    prepare.add_argument("package", type=Path)
    prepare.add_argument("references", type=Path)
    prepare.add_argument("reference")
    for action in (clone, listen):
        action.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        action.add_argument("--x-vector-only", action="store_true")
        action.add_argument("--seed", type=int, default=42)
        action.add_argument("--max-tokens", type=int, default=512)
        action.add_argument("--threads", type=int, default=2)
    for command in (plan, onnx, synth, bench, listen):
        command.add_argument("--piper-python", type=Path, default=Path(sys.executable))
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logging.warning("Unterbrochen. Abgeschlossene Verarbeitungsschritte bleiben gespeichert.")
        return 130


def run(args: argparse.Namespace) -> int:
    settings = Settings.load(args.config)
    workspace = Path(settings.workspace)
    models = workspace / "models"
    backend = LocalSpeech(settings)
    operation = args.command
    if operation == "qwen-doctor":
        import json

        print(json.dumps(runtime(args.device), ensure_ascii=False, indent=2))
        return 0
    if operation == "qwen-speak":
        import tempfile
        from .listening import speed_change

        if not 0.8 <= args.speed <= 1.2:
            raise ValueError("Tempo muss zwischen 0,8 und 1,2 liegen.")
        reference = reference_from_manifest(args.references, args.reference)
        voice = Qwen(args.qwen_model, reference, args.device, args.x_vector_only,
                     args.seed, args.max_tokens, args.threads)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.speed == 1:
            voice.synthesize(args.text, args.output)
        else:
            with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
                raw = Path(temp) / "raw.wav"
                voice.synthesize(args.text, raw)
                speed_change(raw, args.output, args.speed)
        print(args.output)
        return 0
    if operation == "listening-test":
        from .listening import run_listening

        result = run_listening(workspace / "listening", args.script, args.piper_model, args.piper_python,
                               args.qwen_model, args.references, args.reference, args.device, args.limit,
                               args.allow_cpu_suite, args.seed, args.max_tokens, args.threads, args.x_vector_only)
        print(result)
        return 0
    if operation == "qwen-prepare":
        reference = reference_from_manifest(args.references, args.reference)
        print(prepare_qwen(args.package, reference, workspace / "qwen-finetune"))
        return 0
    if operation == "ui":
        from .ui import launch

        launch(settings, args.port)
        return 0
    if operation == "verify-plan":
        verify_plan(args.plan, args.gpu)
        print("Trainingsplan verifiziert.")
        return 0
    if operation == "review":
        Reviews(workspace / "reviews.sqlite3").save(args.dataset, args.clip, args.decision, args.rating,
                                                   args.note, args.text)
        print(republish(workspace, args.dataset))
        return 0
    if operation == "analyze":
        espeak = args.espeak or (Path(settings.espeak_executable) if settings.espeak_executable else None)
        rows = [row for item in read_json(args.dataset / "quality.json") for row in item["segments"]]
        result = {"duration": statistics(rows),
                  "phonetics": coverage(args.dataset / "metadata.csv", args.prompts, espeak)}
        target = workspace / "analyses" / (fingerprint(result) + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, result)
        print(target)
        return 0
    if operation == "package":
        espeak = args.espeak or (Path(settings.espeak_executable) if settings.espeak_executable else None)
        print(export_package(args.dataset, workspace / "packages", args.checkpoint, args.checkpoint_rights,
                             args.environment_lock, args.prompts, espeak, args.validation_fraction,
                             args.seed, args.epochs, args.batch_size))
        return 0
    if operation == "doctor":
        print(f"Python: {sys.version.split()[0]} | FFmpeg: {shutil.which('ffmpeg') or 'fehlt'}")
        print(f"Pakete: {versions()}")
        whisper = Path(settings.whisper_model)
        missing = [name for name in ("model.bin", "config.json", "tokenizer.json")
                   if not (whisper / name).is_file()]
        print(f"Whisper ({settings.whisper_device}): {whisper}"
              + (f" | fehlt: {', '.join(missing)}" if missing else " | bereit"))
        if settings.separate:
            demucs = Path(settings.demucs_repo)
            print(f"Demucs: {demucs} | {'lokale Gewichte vorhanden' if any(demucs.glob('*.th')) else 'fehlt'}")
        for label, path in (("Pyannote", settings.segmentation_model), ("YAMNet", settings.event_model)):
            if path:
                print(f"{label}: {path} | {'bereit' if Path(path).is_file() else 'fehlt'}")
        available = shutil.which("ffmpeg") is not None
        try:
            print(f"PyTorch-Gerät: {device_for(settings.device)}")
        except ImportError:
            print("PyTorch fehlt.")
            available = False
        return 0 if available else 1
    if operation == "profile":
        root = workspace / "profiles"
        revision = profile(recordings(args.manifest, references=True), settings, backend, root)
        result = root / revision
    elif operation == "dataset":
        result = dataset(recordings(args.manifest, references=False), settings, backend,
                         args.profile, args.speaker, args.name)
        print(result)
        info = read_json(result / "manifest.json")
        return 0 if info["clips"] or info["counts"]["pending"] else 2
    elif operation == "train-plan":
        result = training_plan(args.piper_python.absolute(), args.dataset.resolve(), args.checkpoint.resolve(),
                               models / "training", args.epochs, args.batch_size, args.environment_lock)
    elif operation == "export-onnx":
        result = export(args.piper_python.absolute(), args.checkpoint, args.voice_config,
                        models / "onnx", args.training)
    elif operation == "speak":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Piper(args.piper_python.absolute(), args.model).synthesize(args.text, args.output)
        result = args.output
    else:
        prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
        piper_variants = [(str(path.resolve()), Piper(args.piper_python.absolute(), path)) for path in args.models]
        inputs = [[label, digest(variant.model), digest(Path(str(variant.model) + ".json"))]
                  for label, variant in piper_variants]
        variants: list[tuple[str, Synthesizer]] = list(piper_variants)
        if args.mms_model:
            label = f"MMS · {args.mms_model.resolve()}"
            inputs.append([label, model_files(str(args.mms_model))])
            variants.append((label, MMS(args.mms_model)))
        if args.espeak:
            label = f"eSpeak NG · {args.espeak.resolve()}"
            inputs.append([label, digest(args.espeak)])
            variants.append((label, Espeak(args.espeak)))
        key = fingerprint([inputs, prompts, model_files(settings.whisper_model), versions(),
                           str(args.piper_python.absolute()), settings.whisper_device])
        result = workspace / "comparisons" / key
        if not (result / "manifest.json").is_file():
            compare(variants, prompts, backend, result)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

