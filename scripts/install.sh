#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-auto}"
if [[ "$mode" == auto ]]; then
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
        mode=cuda
    else
        mode=cpu
    fi
fi
case "$mode" in
    cpu) index=cpu ;;
    cuda) index=cu128 ;;
    *) echo "Aufruf: bash scripts/install.sh [auto|cpu|cuda]" >&2; exit 2 ;;
esac

for tool in python3 ffmpeg git; do
    command -v "$tool" >/dev/null || {
        echo "Fehlt: $tool. Unter Ubuntu: sudo apt install python3-venv ffmpeg git" >&2
        exit 1
    }
done
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Python 3.10–3.12 erforderlich"'
venv=".venv-$mode"
python3 -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install --upgrade pip
"$python" -m pip install --index-url "https://download.pytorch.org/whl/$index" torch==2.7.1 torchaudio==2.7.1
"$python" -m pip install -e '.[audio,test,onnx,ui]'
if [[ "$mode" == cuda ]]; then
    "$python" -c 'import torch; print(torch.cuda.get_device_name()); print(torch.ones(1, device="cuda"))'
fi
"$python" -m voicelab.cli doctor
echo "Aktivieren mit: source $venv/bin/activate"

