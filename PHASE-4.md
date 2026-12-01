# Phase 4 · Piper und Qwen3-TTS im Hörvergleich

## Modell, Lizenz und Hardware

Der Adapter verwendet den offiziellen **Qwen3-TTS-12Hz-0.6B-Base**-Checkpoint mit festgelegter Revision `5d83992436eae1d760afd27aff78a71d676296fc` und dem integrierten Sprach-Tokenizer. Das Modell unterstützt Deutsch und steht unter Apache-2.0. Das bereitgestellte Modellverzeichnis umfasst rund 2,5 GB. Die Rechte an Referenzaufnahme und Stimme bleiben separat zu dokumentieren. Piper nutzt weiterhin den bestehenden Backend-Vertrag. Beim Piper-ONNX-Modell gelten die Bedingungen der jeweiligen Stimme und ihrer Basis-Checkpoints. [Qwen-Modellkarte](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) · [Piper-Lizenzhinweise](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md)

Die RTX 5060 Ti hat CUDA Compute Capability **12.0** (`sm_120`). Für den hier vorgesehenen PyTorch-Pfad werden ein Blackwell-Wheel und CUDA 12.8 oder neuer verwendet. `qwen-doctor --device cuda` prüft das installierte Wheel, die sichtbare GPU, Matrixmultiplikation und SDPA im tatsächlichen Rechentyp. Die Inferenz wählt BF16 auf unterstützter CUDA-Hardware und FP32 auf der CPU. SDPA benötigt kein separat installiertes FlashAttention-Wheel. [NVIDIA-Architekturliste](https://developer.nvidia.com/cuda/gpus) · [PyTorch-Blackwell-Wheels](https://pytorch.org/blog/pytorch-2-7/)

## Installation und Offline-Betrieb

Die Qwen-Umgebung ist getrennt von der bestehenden MMS-/Gradio-Umgebung. Qwen bindet Transformers 4.57.3, der MMS-Adapter im Voice Lab verwendet Transformers 5. Die folgenden Befehle gelten aus dem Voice-Lab-Stammverzeichnis auf Linux oder Ubuntu WSL.

```bash
sudo apt install python3-venv ffmpeg sox libsndfile1
python3 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[qwen]'
python scripts/fetch_qwen.py
```

Für eine reine CPU-Umgebung kann der PyTorch-Index `https://download.pytorch.org/whl/cpu` verwendet werden. Die Einrichtung lädt Pakete und Modellgewichte herunter. Anschließend arbeitet die Inferenz aus lokalen Dateien.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
voicelab qwen-doctor --device cuda
```

SoX ist eine Abhängigkeit des offiziellen Qwen-Pakets. Die WAV-Referenz des Adapters wird als PCM-Samples übergeben. Ein Warnhinweis des offiziellen Pakets über fehlendes FlashAttention kann bei funktionierendem SDPA erscheinen.

## Referenzen und Einzelprobe

Die WAV-Datei braucht 3 bis 30 Sekunden, Mono-PCM16, eine einzelne Stimme und eine dokumentierte Freigabe. Verwende für ICL das wortgetreue Transkript. `--x-vector-only` ermöglicht den Vergleich mit reiner Sprecherkonditionierung. Der Adapter hält Modell und vorbereiteten Referenzprompt im laufenden Prozess vor. Beide Backends erfüllen `voicelab.tts.Synthesizer` mit `synthesize(text, output)`.

`data/qwen-references.yaml`

```yaml
neutral:
  path: references/stimme-neutral.wav
  text: Guten Morgen. Ich habe die Unterlagen für Sie vorbereitet.
  rights: freigabe-studio-01
  training_allowed: true
ruhig:
  path: references/stimme-ruhig.wav
  text: Guten Morgen. Ich habe die Unterlagen für Sie vorbereitet.
  rights: freigabe-studio-01
  training_allowed: true
```

```bash
voicelab qwen-speak models/qwen3-tts-0.6b data/qwen-references.yaml neutral \
  'Guten Morgen. Ich stehe Ihnen zur Verfügung.' work/qwen-probe.wav --device cuda
```

## Einheitlicher Hörtest

```bash
voicelab listening-test models/voice.onnx models/qwen3-tts-0.6b \
  data/qwen-references.yaml neutral --device cuda \
  --piper-python /pfad/zur/piper-venv/bin/python
```

Der Lauf exportiert die sieben Texte aus `config/hoertest.yaml`. `blind/` enthält je Situation A/B-WAVs in Mono-PCM16 bei 24 kHz mit einheitlicher Ziellautheit. Höre die Proben anhand von `hoertest.tsv` und öffne `blind-key.json` erst nach der Bewertung. `raw/` enthält unveränderte Synthese-WAVs und die Laufzeitberichte.

Die Messung verwendet getrennte Prozesse, beobachtet den RSS der Prozessfamilie im 25-ms-Raster und erfasst bei Qwen CUDA-Peaks für PyTorch-Allokation und reservierten Speicher. Der RTF ist Generierungszeit geteilt durch Dauer der unveränderten WAV. Die Qwen-Vorbereitung einschließlich Modellladung und Referenzprompt steht separat im Bericht. Piper nutzt derzeit einen Subprozess je Clip, dessen Start und Modellladung in der Zeit enthalten sind. Der Hörtest speichert vollständige Äußerungen. Die Zeit bis zum ersten Audioblock ist eine separate Messung für einen späteren Streaming-Backend-Test.

Ein kurzer CPU-Lauf ist über `--device cpu --limit 1` möglich. Dafür kannst du mit `--script` eine lokale YAML-Datei mit einer sehr kurzen Phrase angeben. Ein kleines `--max-tokens` eignet sich für einen Funktionstest und kann die Ausgabe abschneiden. Für Klangvergleiche verwende das normale Limit.

## Prosodie gezielt abhören

| Versuch | Durchführung | Aussage |
| --- | --- | --- |
| Emotion und Grundton | Gleichen Text mit den gleichlautenden Referenzen `neutral` und `ruhig` erzeugen. Danach ICL und `--x-vector-only` vergleichen. | Zeigt, ob sich die Darbietung der Referenz hörbar überträgt. Base hat keinen dokumentierten Emotionsregler. |
| Hervorhebung und Pausen | Gleiche Wörter mit einer geänderten Komma-/Punktsetzung oder einem eingeschobenen Gedankenstrich erzeugen. Seed und Referenz konstant halten. | Zeigt die Wirkung der Textoberfläche. Base stellt keine SSML-Betonung bereit. |
| Tempo | Dieselbe Synthese bei `--speed 1.0` und `--speed 0.92` anhören. | FFmpeg-Zeitstretch verändert die Dauer nach der Synthese. Das Experiment trennt Sprechtempo von der Frage, wie Qwen Satzmelodie erzeugt. |
| Trockener Humor und Code-Switching | Die Situationen 5 und 7 jeweils auf Natürlichkeit, Timing und Artikulation der englischen Begriffe prüfen. | Die Laufzeit fordert Deutsch für die gesamte Äußerung an. Der tatsächliche Sprachwechsel wird im Hörtest beurteilt. |

Das Base-API stellt die Voice-Clone-Referenz und Sampling-Parameter bereit. Instruktionssteuerung anderer Qwen-Varianten ist eine getrennte Architekturentscheidung. [Offizielles Base-API](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py)

## Fine-Tuning vorbereiten

```bash
voicelab qwen-prepare /pfad/zum/phase-3-paket data/qwen-references.yaml neutral
```

Der Export überprüft das Phase-3-Paket und kopiert die freigegebenen Trainings- und Validierungs-WAVs. `train_raw.jsonl` und `validation_raw.jsonl` nutzen Qwens Felder `audio`, `text`, `ref_audio` und dieselbe Referenz. Die Pfade gelten relativ zum Exportordner. Die Validierungsquellen bleiben separat. Der aktuelle Upstream-SFT-Aufruf verwendet nur die Trainings-JSONL.

Auf dem GPU-Rechner können nach erfolgreichem CUDA-Smoke-Test die Upstream-Skripte aus einem festgehaltenen Git-Stand verwendet werden. Der aktuelle SFT-Stand setzt FlashAttention 2 direkt im Quellcode. In einer Arbeitskopie kann der folgende, überprüfbare Ersatz SDPA wählen. Lege Paket-Lock und Git-Commit neben dem Experiment ab.

```bash
git clone https://github.com/QwenLM/Qwen3-TTS.git work/Qwen3-TTS
git -C work/Qwen3-TTS rev-parse HEAD > work/qwen-upstream-revision.txt
python -m pip freeze --all > work/qwen-requirements.lock
python - <<'PY'
from pathlib import Path
path = Path("work/Qwen3-TTS/finetuning/sft_12hz.py")
source = path.read_text(encoding="utf-8")
old = 'attn_implementation="flash_attention_2"'
if source.count(old) != 1:
    raise SystemExit("Upstream hat sich geändert. Attention-Option des gewählten Commits prüfen.")
path.write_text(source.replace(old, 'attn_implementation="sdpa"'), encoding="utf-8")
PY
```

Die folgenden Befehle sind für die spätere GPU-Phase. Ersetze den Pfad zum Exportordner. Kodierung und Training sind getrennte Schritte.

```bash
lab="$PWD"
cd /pfad/zum/qwen-finetune-export
python "$lab/work/Qwen3-TTS/finetuning/prepare_data.py" --device cuda:0 \
  --tokenizer_model_path "$lab/models/qwen3-tts-0.6b/speech_tokenizer" \
  --input_jsonl train_raw.jsonl --output_jsonl train_with_codes.jsonl

python "$lab/work/Qwen3-TTS/finetuning/sft_12hz.py" \
  --init_model_path "$lab/models/qwen3-tts-0.6b" --output_model_path output \
  --train_jsonl train_with_codes.jsonl --batch_size 1 --lr 2e-6 \
  --num_epochs 1 --speaker_name jarvis
```

Die Einstellung mit Batchgröße 1 ist ein Startwert für die Speicherprüfung auf der RTX 5060 Ti. Die konkrete VRAM-Auslastung hängt unter anderem von Cliplängen und Trainingskernel ab. Der Phase-4-Adapter liest den Base-Checkpoint. Das Upstream-SFT-Beispiel prüft den erzeugten Checkpoint anschließend über die CustomVoice-API. [Qwen-Fine-Tuning-Anleitung](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning)

