"""Loopback-only Gradio interface for importing rights-cleared audio and reviewing clips."""

import os
import shutil
from pathlib import Path

from .audio import read_wave
from .backends import LocalSpeech
from .config import Recording, Settings
from .pipeline import dataset, profile
from .phonetics import coverage
from .quality import clip_quality, ordered, statistics
from .review import Reviews, candidate_path, republish
from .storage import digest, identifier, read_json, staging, write_json


def import_files(workspace: Path, files: list[str], rights: str, confirmed: bool, speaker: str | None,
                 session: str | None = None) -> list[Recording]:
    if not confirmed or not rights or not rights.strip() or not files:
        raise ValueError("Dateien, Rechtebeleg und Bestätigung sind erforderlich.")
    if speaker is not None:
        identifier(speaker)
    if session:
        identifier(session)
    base = workspace / "uploads" / ("references" if speaker else "sources")
    records = []
    for value in files:
        path = Path(value)
        key = digest(path)
        target = base / key
        if not (target / "manifest.json").is_file():
            with staging(target) as folder:
                shutil.copyfile(path, folder / "audio")
                write_json(folder / "manifest.json", {"speaker": speaker, "rights": rights.strip(),
                                                       "label": path.name})
        info = read_json(target / "manifest.json")
        if info["speaker"] != speaker or info["rights"] != rights.strip():
            raise ValueError("Die Datei ist bereits mit abweichender Zuordnung oder Freigabe registriert.")
        records.append(Recording(target / "audio", info["rights"], speaker, session or None,
                                 label=info.get("label", path.name)))
    return records


def make_app(settings: Settings):
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import gradio as gr

    workspace = Path(settings.workspace).resolve()
    reviews = Reviews(workspace / "reviews.sqlite3")

    def roots(kind: str) -> list[str]:
        pattern = "*/manifest.json" if kind == "profiles" else "*/*/manifest.json"
        return sorted(path.parent.relative_to(workspace / kind).as_posix()
                      for path in (workspace / kind).glob(pattern)
                      if (kind == "profiles" or "dataset_name" in read_json(path)))

    def selection(kind: str, value: str) -> Path:
        if value not in roots(kind):
            raise ValueError("Bitte einen vorhandenen Eintrag auswählen.")
        return workspace / kind / value

    def add_refs(files, speaker, rights, confirmed):
        if not speaker:
            raise ValueError("Bitte eine Sprecherkennung angeben.")
        added = import_files(workspace, files, rights, confirmed, identifier(speaker))
        return f"{len(added)} Referenzdatei(en) registriert."

    def build_profile():
        records = []
        for manifest in sorted((workspace / "uploads" / "references").glob("*/manifest.json")):
            info = read_json(manifest)
            records.append(Recording(manifest.parent / "audio", info["rights"], info["speaker"],
                                     label=info.get("label")))
        if not records:
            raise ValueError("Bitte zuerst Referenzen importieren.")
        value = profile(records, settings, LocalSpeech(settings), workspace / "profiles")
        return gr.Dropdown(choices=roots("profiles"), value=value), f"Profil gespeichert · {value[:12]}"

    def extract(files, profile_id, speaker, name, session, rights, confirmed):
        root = selection("profiles", profile_id)
        records = import_files(workspace, files, rights, confirmed, None, session)
        result = dataset(records, settings, LocalSpeech(settings), root, speaker, name)
        relative = result.relative_to(workspace / "datasets").as_posix()
        return gr.Dropdown(choices=roots("datasets"), value=relative)

    def rows_for(value):
        report = read_json(selection("datasets", value) / "quality.json")
        return [dict(row, source_name=item.get("source_name", item["source"][:12]))
                for item in report for row in item["segments"]]

    def list_clips(value, status, order):
        rows = rows_for(value) if value else []
        if order == "Qualität":
            rows = ordered(rows)
        choices = []
        for row in rows:
            if status != "Alle" and row["status"] != status:
                continue
            score = (row.get("quality") or clip_quality(row))["score"]
            points = f"{score:.0f}/100" if score is not None else "–"
            choices.append((f"{row['status']} · {points} · {row['source_name'][:36]} · {row['start']:.2f}–{row['end']:.2f} s · "
                            f"{(row.get('text') or ', '.join(row['reasons']))[:80]}", row["id"]))
        return gr.Dropdown(choices=choices, value=None), statistics(rows)

    def phonetic_report(value):
        root = selection("datasets", value)
        executable = Path(settings.espeak_executable) if settings.espeak_executable else None
        return coverage(root / "metadata.csv", Path("config/phonetic-prompts.txt"), executable)

    def listen(value, clip):
        if not value or not clip:
            return None, {}, "pending", None, "", ""
        row = next((row for row in rows_for(value) if row["id"] == clip), None)
        if row is None:
            raise ValueError("Der Clip gehört zu einer anderen Revision.")
        samples, rate = read_wave(candidate_path(workspace, row))
        choice = row.get("review") or {}
        details = dict(row, quality=row.get("quality") or clip_quality(row))
        return ((rate, samples.copy()), details, choice.get("decision", "pending"),
                choice.get("rating"), choice.get("note", ""), row.get("text") or "")

    def save(value, clip, decision, rating, note, transcript):
        path = selection("datasets", value)
        reviews.save(path, clip, decision, rating, note or "", transcript)
        updated = republish(workspace, path).relative_to(workspace / "datasets").as_posix()
        return gr.Dropdown(choices=roots("datasets"), value=updated), "Entscheidung gespeichert."

    def guarded(handler):
        def callback(*args):
            try:
                return handler(*args)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                raise gr.Error(str(error)) from error
        return callback

    with gr.Blocks(title="JARVIS Voice Lab", analytics_enabled=False) as app:
        gr.Markdown("# JARVIS Voice Lab")
        with gr.Tab("Referenzen"):
            ref_files = gr.File(label="Referenzaufnahmen", file_count="multiple", type="filepath")
            ref_speaker = gr.Textbox(label="Sprecherkennung")
            ref_rights = gr.Textbox(label="Rechtebeleg")
            ref_ok = gr.Checkbox(label="Verarbeitung und Stimmtraining sind freigegeben")
            ref_status = gr.Textbox(label="Status", interactive=False)
            gr.Button("Referenzen importieren").click(
                guarded(add_refs), [ref_files, ref_speaker, ref_rights, ref_ok], ref_status)
            build = gr.Button("Voice-DNA-Profil erstellen")
        with gr.Tab("Extraktion"):
            profile_id = gr.Dropdown(choices=roots("profiles"), label="Voice-DNA-Profil")
            sources = gr.File(label="Audio- und Videodateien", file_count="multiple", type="filepath")
            speaker = gr.Textbox(label="Zielsprecher", value="jarvis")
            name = gr.Textbox(label="Datensatzname", value="jarvis")
            session = gr.Textbox(label="Gemeinsame Aufnahme­sitzung (optional)")
            rights = gr.Textbox(label="Rechtebeleg")
            allowed = gr.Checkbox(label="Verarbeitung und Stimmtraining sind freigegeben")
            start = gr.Button("Clips extrahieren", variant="primary")
        with gr.Tab("Clip-Prüfung"):
            revision = gr.Dropdown(choices=roots("datasets"), label="Datensatzrevision")
            flt = gr.Dropdown(["Alle", "pending", "accepted", "rejected"], value="Alle", label="Statusfilter")
            order = gr.Dropdown(["Qualität", "Zeitfolge"], value="Qualität", label="Sortierung")
            clip = gr.Dropdown(label="Clip")
            duration = gr.JSON(label="Sprachdauer in Sekunden")
            audio = gr.Audio(label="Hörprobe", interactive=False)
            details = gr.JSON(label="Analyse")
            decision = gr.Radio(["pending", "approved", "rejected"], value="pending", label="Entscheidung")
            rating = gr.Dropdown([1, 2, 3, 4, 5], label="Bewertung")
            note = gr.Textbox(label="Notiz")
            transcript = gr.Textbox(label="Geprüftes Transkript")
            status = gr.Textbox(label="Status", interactive=False)
            gr.Button("Entscheidung speichern", variant="primary").click(
                guarded(save), [revision, clip, decision, rating, note, transcript], [revision, status])
            with gr.Accordion("Lautabdeckung der freigegebenen Clips", open=False):
                gr.Button("Lautabdeckung berechnen").click(
                    guarded(phonetic_report), revision, gr.JSON(label="Phonetische Auswertung"))
        build.click(guarded(build_profile), outputs=[profile_id, ref_status], concurrency_id="inference")
        start.click(guarded(extract), [sources, profile_id, speaker, name, session, rights, allowed], revision,
                    concurrency_id="inference")
        for control in (revision, flt, order):
            control.change(guarded(list_clips), [revision, flt, order], [clip, duration])
        clip.change(guarded(listen), [revision, clip], [audio, details, decision, rating, note, transcript])
    return app


def launch(settings: Settings, port: int) -> None:
    app = make_app(settings)
    from gradio.themes import Base

    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=port, share=False, show_error=True,
        theme=Base(font=["system-ui", "sans-serif"], font_mono=["monospace"]), footer_links=[])

