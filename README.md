# JARVIS Voice Lab

Eigenständige lokale CLI für einen deutschen Einzelsprecher-Datensatz und Piper-Stimmen. Entwicklung, Modelle und Laufzeit sind von FreeJarvis getrennt. Die später übertragbaren Artefakte sind `voice.onnx` und `voice.onnx.json`.

## Installation unter Ubuntu WSL 2

Python 3.10–3.12, FFmpeg und Git werden vorausgesetzt. Für kurze Tests mit synthetischer deutscher Sprache kommt eSpeak NG hinzu.

```bash
sudo apt update
sudo apt install python3-venv ffmpeg git espeak-ng build-essential
bash scripts/install.sh auto
source .venv-cpu/bin/activate
voicelab doctor
python scripts/fetch_models.py
python -m pytest
```

`auto` prüft bei der Installation auf eine verfügbare NVIDIA-GPU. Am Trainingsrechner `source .venv-cuda/bin/activate` verwenden. Der CUDA-Installationspfad verwendet PyTorch 2.7.1 mit CUDA 12.8 und prüft eine echte Tensoroperation auf der GPU. Unter WSL liefert der NVIDIA-Treiber auf dem Windows-Host die GPU-Anbindung. Der Intel-UHD-Rechner nutzt den CPU-Pfad. [PyTorch-Installationsmatrix](https://pytorch.org/get-started/previous-versions/)

Die Installation und `fetch_models.py` sind die Online-Schritte. Die Verarbeitung verwendet anschließend die lokalen Modelle. Standardmäßig läuft Demucs auf CUDA, wenn PyTorch die GPU erkennt. Silero, Sprecher-Encoder und Whisper laufen standardmäßig auf CPU. `whisper_device: cuda` setzt zusätzlich die für CTranslate2 passenden CUDA-12- und cuDNN-9-Bibliotheken voraus. Für einen höheren Transkriptionsstandard kann ein lokales mehrsprachiges `large-v3`-Modell eingerichtet werden. `fetch_models.py --help` zeigt die Optionen für eine feste Modellrevision. [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)

## Rechte und Sprecherprofil

Lege eigene Manifeste unter `data/` ab. Die Pfade werden relativ zum Manifest aufgelöst. Für jede Datei muss eine Freigabe zur Verarbeitung und zum Stimmtraining vorliegen. `rights` verweist auf einen lokal aufbewahrten Beleg. Verwende Sprecherkennungen und Referenzen auf Belege, die beim Weitergeben eines Datensatzes keine personenbezogenen Angaben offenlegen.

`data/references.yaml`

```yaml
- path: references/aufnahme-01.wav
  speaker: jarvis
  training_allowed: true
  rights: einwilligung-2026-01
- path: references/aufnahme-02.wav
  speaker: jarvis
  training_allowed: true
  rights: einwilligung-2026-01
```

`data/sources.yaml`

```yaml
- path: recordings/sitzung-02.mp4
  training_allowed: true
  rights: einwilligung-2026-01
```

```bash
profile=$(voicelab profile data/references.yaml)
dataset=$(voicelab dataset data/sources.yaml "$profile" jarvis --name jarvis)
```

Verwende für das Profil saubere Einzelsprecher-Referenzen aus mehreren Aufnahmen. Mit zusätzlichen freigegebenen Referenzsprechern kann die Pipeline die Zuordnung anhand des Abstands zur nächstbesten Übereinstimmung prüfen. Der Sprechervergleich verwendet normalisierte Resemblyzer-Embeddings und Kosinusähnlichkeit. Überlappende Stimmen, Gesang und stark verfremdete Stimmen können die Zuordnung verfälschen. Verwende getrennte Sitzungen für Referenz, Training und spätere Hörproben.

## Datensatz

FFmpeg decodiert die erste Audiospur aus WAV, MP3 oder Video. Demucs erzeugt `vocals.wav` und `no_vocals.wav`. Der zweite Stem bündelt Musik und sonstige Hintergrundanteile. Effekte im Sprachstem können erhalten bleiben. Bei sauberen Studioaufnahmen kann `separate: false` Transformationsartefakte vermeiden. Die Sprachspur wird mit EBU-R128-Lautheitsmessung normalisiert und als Mono-PCM gespeichert. Silero analysiert eine synchron resampelte 16-kHz-Fassung, Whisper transkribiert die Segmente auf Deutsch. [Demucs](https://github.com/facebookresearch/demucs)

`config/lab.yaml` enthält Schwellen für Dauer, RMS, Spitzen-Clipping, Sprecherähnlichkeit und Whisper-Konfidenz. `quality.json` hält die Segmentgrenzen, Messwerte und Ablehnungsgründe fest. Automatische Akzeptanz ist ein erster Filter. Prüfe vor dem Training Texttreue, Atmung, Raumklang, Schnittgrenzen und verbleibende Musik durch Anhören. Dokumentiere Korrekturen in einer eigenen Datensatzrevision. Ein Export ohne akzeptierte Segmente gibt Status 2 zurück und enthält weiterhin den Qualitätsbericht.

Der Export enthält `wav/`, Piper-kompatible `metadata.csv` mit `datei.wav|Text`, `quality.json` und `manifest.json`. Die Revisionskennung berücksichtigt Quellen, Rechteverweise, Sprecherprofil, Konfiguration sowie Modell- und Softwareversionen. Bei einem Abbruch denselben Befehl wiederholen. Abgeschlossene Audioaufbereitung, Transkriptionen und Aufnahmen bleiben im Cache. Bei Änderungen an Rohdateien, Gewichten oder Konfiguration entsteht eine neue Revision. Rohdaten, Profile, Caches, Datensätze und Modelle liegen in ignorierten Verzeichnissen. Bewahre vertrauliche Daten und Zugangsdaten außerhalb des Repositories auf.

## Piper-Fine-Tuning am Trainingsrechner

Richte Piper in einer eigenen Python-Umgebung ein und verwende einen lizenzierten, kompatiblen Piper-medium-Checkpoint mit 22.050 Hz. Verwende einen Piper-Commit mit `--model.warmstart_ckpt` und `--model.mos_metric` und notiere den Commit. Der Plan erzeugt einen Aufruf mit absoluten Pfaden. Das Fine-Tuning übernimmt die Gewichte und beginnt mit einem frischen Optimierer bei Epoche null. Das optionale MOS-Modell ist deaktiviert, damit Piper im Training keine Gewichte aus dem Netz abruft. [Offizielle Piper-Trainingsanleitung](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md)

Installiere für Piper die Trainingsabhängigkeiten und baue die Erweiterung für das phonetische Alignment gemäß der Anleitung des gewählten Commits. Auf der RTX 5060 Ti braucht auch diese Python-Umgebung ein PyTorch mit Blackwell-Unterstützung. PyTorch 2.7.1 mit CUDA 12.8 vermeidet zugleich die Änderung des standardmäßigen ONNX-Exporters ab PyTorch 2.9. Prüfe mit `python -m piper.train fit --help` die Verfügbarkeit der Trainingsoptionen.

```bash
plan=$(voicelab train-plan "$dataset" models/base.ckpt --epochs 1200 --batch-size 16 \
    --piper-python /pfad/zur/piper-venv/bin/python)
python -c 'import json, subprocess, sys; subprocess.run(json.load(open(sys.argv[1], encoding="utf-8"))["argv"], check=True)' \
    "$plan/manifest.json"
```

Der Plan selbst startet kein Training. Zum Wiederaufnehmen `--model.warmstart_ckpt <Basis>` beim Aufruf durch `--ckpt_path <eigener Checkpoint>` ersetzen. Kontrolliere Checkpoint und `voice.json` vor der Übergabe an den Export. Für das Klangziel eignen sich freigegebene Studioaufnahmen mit gleichmäßiger Mikrofonposition, ruhigem Tempo, klarer deutscher Artikulation und der gewünschten britisch angehauchten Intonation. Piper verwendet deutsche Phonemisierung. Rhythmus und Stimmcharakter stammen aus der stimmlichen Darbietung im Korpus.

## Export, Synthese und Vergleich

```bash
voice=$(voicelab export-onnx models/final.ckpt "$plan/voice.json" --training "$plan" \
    --piper-python /pfad/zur/piper-venv/bin/python)
voicelab speak "$voice/voice.onnx" "Guten Abend." work/probe.wav \
    --piper-python /pfad/zur/piper-venv/bin/python
voicelab compare config/eval.txt models/version-a.onnx "$voice/voice.onnx" \
    --piper-python /pfad/zur/piper-venv/bin/python
```

Der Export prüft den ONNX-Graphen und führt eine kurze Piper-Synthese aus. Das Manifest protokolliert Prüfsummen und den optional zugeordneten Trainingsplan. Der Vergleich erstellt dieselben Testphrasen pro Version. Er protokolliert Whisper-basierte Wortfehlerrate, Realzeitfaktor einschließlich Modellstart und Signalwerte. Beurteile Natürlichkeit, Aussprache, Ruhe, Prosodie und Artefakte zusätzlich im direkten Hörvergleich. `voicelab.tts.Synthesizer` definiert die Schnittstelle für alternative Engines. Ein Adapter implementiert `synthesize(text, output)` und schreibt Mono-PCM16-WAV für denselben Vergleich.

## Tests

`python -m pytest` testet WAV-, MP3- und Videoimport mit erzeugten Audiosignalen, den Wiederanlauf nach einer simulierten Unterbrechung, Rechteprüfung, Sprecherentscheidung, Datensatz- und Trainingsplanformat sowie die Vergleichsmetriken. Die schnellen Pipeline-Tests verwenden kontrollierte Backend-Rückgaben.

Nach der lokalen Modellbereitstellung prüft `VOICELAB_MODEL_SMOKE=1 python -m pytest tests/test_local_models.py` den realen CPU-Pfad mit zwei kurzen, lokal erzeugten deutschen Sprachproben. Das ändert keine Gewichte. ONNX- und Piper-Synthese lassen sich mit einem eigenen kompatiblen Checkpoint über `export-onnx` gemeinsam prüfen.

Mit `VOICELAB_SMOKE_PIPER=/pfad/zur/freigegebenen/teststimme.onnx` und installiertem `piper-tts` erzeugt derselbe Test seine Sprachproben über Piper. `VOICELAB_CONFIG` wählt bei Bedarf eine abweichende YAML-Datei.

## Phase 2 · Voice-DNA und Clip-Prüfung

```bash
python -m pip install -e '.[ui]'
python scripts/fetch_models.py
voicelab ui
```

Öffne `http://127.0.0.1:7860`. Importiere in **Referenzen** mindestens zwei saubere Einzelsprecher-Aufnahmen pro Sprecher und erstelle das Voice-DNA-Profil. Registrierte Referenzen bleiben verfügbar. In **Extraktion** wählst du das Profil, den Zielsprecher und die freigegebene Quelle. In **Clip-Prüfung** kannst du Kandidaten einschließlich abgelehnter Clips anhören, Gründe und Sprecherwerte lesen, eine Bewertung von 1 bis 5 hinterlegen und die Entscheidung speichern. Die Oberfläche lauscht auf der lokalen Loopback-Adresse. Gradio-Telemetrie ist standardmäßig deaktiviert.

Das Profil speichert je Aufnahme Prüfsumme, Rechtebeleg und Embedding. Referenzaufnahmen tragen gleich viel zum Sprecherzentrum bei, auch wenn sie unterschiedlich lang sind. Unstimmige Referenzen werden anhand der paarweisen Mindestähnlichkeit gemeldet. Bekannte Vergleichssprecher verbessern die Prüfung des Abstands zum nächstbesten Treffer. Phase-1-Profile mit Sprecherzentren bleiben lesbar. Für die neue Referenzprüfung erstelle ein aktuelles Profil.

Silero findet Sprache. Pyannote untersucht auf der CPU Ausschnitte von zehn Sekunden mit Kontext an den Fensterrändern, teilt Abschnitte bei stabilen Sprecherwechseln und misst aufeinanderfolgende Frames mit Überlappung. Danach vergleicht Resemblyzer die Kandidaten mit allen bekannten Stimmen. YAMNet schätzt Musik und Störgeräusche auf der bereinigten Spur. Clipping wird zusätzlich auf dem unbearbeiteten Mono-Signal geprüft. Der Satzfilter verwendet Dauer, Whisper-Konfidenz, Satzanfang und Schlusszeichen als Indizien. Kurze Antworten, Eigennamen und automatische Interpunktion können die Heuristik beeinflussen. Ähnliche oder identische Sequenzen werden über PCM-Prüfsummen und über Text plus zeitversetzte Lautstärkehüllkurve geprüft. Wiederholungen mit deutlichen Tempo- oder Textänderungen können dem Filter entgehen. [Pyannote-Modell](https://huggingface.co/onnx-community/pyannote-segmentation-3.0) · [YAMNet-ONNX](https://huggingface.co/audiomagic/yamnet-onnx)

Alle Schwellen stehen in `config/lab.yaml`. Bei älteren Konfigurationen ohne `segmentation_model` und `event_model` bleiben diese Prüfungen deaktiviert. Standardmäßig wartet ein technisch geeigneter Kandidat auf die manuelle Freigabe. Freigaben und Ablehnungen werden in `work/reviews.sqlite3` gespeichert, jede Änderung erzeugt eine eigene Datensatzrevision. Überlappung, Clipping, Duplikate, falsche oder unklare Sprecherzuordnung und die Segmentdauer bleiben Sperrgründe. Die Gründe bleiben auch nach einer manuellen Entscheidung im Qualitätsbericht sichtbar. Behalte den Segmentcache, solange Kandidaten anhörbar bleiben sollen.

```bash
voicelab review "$dataset" <clip-id-aus-quality.json> approved --rating 5 --note "Text und Stimme geprüft"
```

## Phase 2 · Reproduzierbarer Trainingsplan

Erzeuge auf dem Zielrechner mit der Piper-Python-Umgebung einen Paket-Lock und verwende die veröffentlichte, freigegebene Datensatzrevision.

```bash
/pfad/zur/piper-venv/bin/python -m pip freeze --all > work/piper-requirements.lock
plan=$(voicelab train-plan "$dataset" models/base.ckpt --epochs 1200 --batch-size 16 \
  --piper-python /pfad/zur/piper-venv/bin/python --environment-lock work/piper-requirements.lock)
voicelab verify-plan "$plan" --gpu
```

Die Prüfung verifiziert Checkpoint, alle Trainings-WAVs, Transkripte, Split-Dateien und den optionalen Paket-Lock. `--gpu` führt eine einzelne CUDA-Tensoroperation aus. Bei mindestens drei Quellaufnahmen hält der Plan ganze Quellen als externe Hörtestmenge zurück. `holdout.csv` bleibt bei weniger Quellen leer. Piper verwaltet seinen internen Validierungssplit innerhalb von `train.csv`. Seed und deterministische Lightning-Einstellung sind festgelegt. Prüfe die Modell- und Treiberversion beim Übertragen des Plans. Der Plan und die Prüfung starten kein Training.

## Phase 2 · Lokaler TTS-Vergleich

```bash
python -m pip install -e '.[tts]'
python scripts/fetch_models.py --mms-dir models/mms-deu
voicelab compare config/eval.txt models/voice.onnx --mms-model models/mms-deu \
  --espeak "$(command -v espeak-ng)" --piper-python /pfad/zur/piper-venv/bin/python
```

Piper und MMS sind neuronale Stimmen. eSpeak NG bietet eine schnelle, regelbasierte Referenz. Das deutsche MMS-Modell steht unter CC BY-NC 4.0 und dient hier dem lokalen, nichtkommerziellen Vergleich. Der Bericht speichert die unveränderten Hörproben, Word Error Rate und Laufzeit. Wortfehlerrate misst Verständlichkeit und ASR-Übereinstimmung. Beurteile Natürlichkeit, Prosodie und den gewünschten Stimmcharakter anhand der WAV-Dateien. [MMS-DEU-Modellkarte](https://huggingface.co/facebook/mms-tts-deu) · [eSpeak NG](https://github.com/espeak-ng/espeak-ng)

Der Mehrsprecher-Test verwendet zwei synthetisierte Piper-Stimmen mit CC0-Trainingskorpora, zwei Referenzen je Stimme, einen Dialog mit Sprachüberlappung und prozedural erzeugtes Rauschen. Führe ihn mit `VOICELAB_MULTISPEAKER=1` und `VOICELAB_VOICE_A` sowie `VOICELAB_VOICE_B` als Pfaden zu den jeweiligen ONNX-Dateien aus. `VOICELAB_CONFIG` muss auf eine Konfiguration mit Pyannote, YAMNet und Whisper zeigen. [Thorsten-Modellkarte](https://huggingface.co/rhasspy/piper-voices/blob/main/de/de_DE/thorsten/medium/MODEL_CARD) · [Kerstin-Modellkarte](https://huggingface.co/rhasspy/piper-voices/blob/main/de/de_DE/kerstin/low/MODEL_CARD)

## Phase 3 · Zielstimme kuratieren

Nutze mehrere freigegebene Aufnahmen je Zielsprecher. Gleichmäßiger Mikrofonabstand, ruhiges Tempo und vollständige deutsche Sätze helfen, den gewünschten Charakter aus dem Material zu lernen. Bei Quellen aus derselben Aufnahmesitzung gib in der YAML-Liste dieselbe `session` an. Beim Aufteilen in Training und Validierung bleibt eine solche Sitzung vollständig in einem Teil. Ohne `session` dient die Prüfsumme der Quelldatei als Gruppierung.

```yaml
- path: recordings/lange-aufnahme.mp4
  session: studio-01
  training_allowed: true
  rights: freigabe-studio-01
```

FFmpeg importiert die erste Tonspur blockweise. `chunk_seconds` steht standardmäßig auf 300. Die Aufbereitung läuft je Block auf begrenzten PCM-Daten und speichert Zwischenergebnisse im Workspace. `timeline.tsv` und `quality.json` enthalten Zeitstempel relativ zum Beginn der Quelle, inklusive Kandidaten anderer Sprecher und abgelehnter Ausschnitte. Clips unmittelbar an künstlichen Blockgrenzen erhalten den Sperrgrund `chunk_edge`. Längere Aufnahmen belegen entsprechend mehr Speicherplatz für Zwischendateien.

In Gradio zeigt **Clip-Prüfung** die nach Qualität oder Zeit sortierten Kandidaten und die Dauer je Freigabestatus. Beim Anhören kannst du das Transkript korrigieren. Die automatisch erkannte Fassung bleibt im Qualitätsbericht. Der Rangwert kombiniert Sprecherähnlichkeit, Whisper-Konfidenz, erkannte Störungen und Signalqualität. Whisper-Konfidenz dient als Verständlichkeitsindikator. Aussprache, Prosodie und tatsächlichen Wortlaut prüfst du beim Anhören.

### Lautabdeckung

```bash
voicelab analyze "$dataset" --prompts config/phonetic-prompts.txt
```

Die Analyse nutzt eSpeak NG aus dem Suchpfad. Alternativ kannst du `--espeak` oder `espeak_executable` in YAML setzen. Gradio zeigt denselben Bericht für das Standard-Referenzskript. Er zählt deutsche Einzellaute sowie wortinterne Zwei- und Drei-Lautfolgen aus den freigegebenen Transkripten. Fehlstellen und Vorschläge für weitere Aufnahmesätze beziehen sich auf das gewählte Referenzskript. Dessen Abdeckung kann durch Begriffe und Sprechmuster der späteren Assistentennutzung erweitert werden.

### Trainingspaket für den GPU-Rechner

```bash
voicelab package "$dataset" models/base.ckpt \
  --checkpoint-rights "Freigabe und Lizenzkette des Basischeckpoints" \
  --environment-lock work/piper-requirements.lock --epochs 1200
```

Der Export benötigt manuell freigegebene Clips aus mindestens zwei getrennten Quellen bzw. Sitzungen, einen kompatiblen, für diesen Einsatz freigegebenen Piper-Medium-Checkpoint und den auf dem Zielrechner erstellten Paket-Lock. Der Anteil der Validierung richtet sich näherungsweise nach der Dauer. Der Export enthält getrennte WAV-Verzeichnisse und Metadaten, Freigabe- und Quellenprovenienz, Lautberichte, Checkpoint, Paket-Lock und Prüfsummen. Transportiere den gesamten Unterordner aus `work/packages/`. Die Dateipfade des Prüf- und Startskripts werden relativ zum Zielordner aufgelöst.

```bash
python run_piper.py
python run_piper.py --gpu
```

Der erste Befehl prüft die Integrität der Paketdateien. Der zweite prüft zusätzlich den Paket-Lock und führt eine kleine CUDA-Tensoroperation aus. `validation/` ist die externe Hör- und Evaluationsmenge. Piper bildet seinen internen Entwicklungs-Split aus `train/`. Für Training gibt es einen ausdrücklichen `--train`-Aufruf.

[Vergleich lokaler TTS-Architekturen](TTS-ARCHITEKTUREN.md)

## Phase 4 · Lokaler Hörvergleich

Der experimentelle Qwen3-TTS-0.6B-Adapter ergänzt Piper. `qwen-doctor` prüft CUDA, `qwen-speak` erzeugt eine Probe aus freigegebener Referenz, `listening-test` erzeugt WAV-Paare und Messwerte, `qwen-prepare` konvertiert ein freigegebenes Phase-3-Paket für Qwen.

[Installation, GPU-Befehle, Hörtest und Fine-Tuning-Vorbereitung](PHASE-4.md)

