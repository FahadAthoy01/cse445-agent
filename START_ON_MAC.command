#!/bin/bash
# Double-click this file on a Mac. It does everything and changes nothing outside this folder:
#   1. gets Ollama (official release, checksum tested) and llama3.2:3b (about 2 GB)
#   2. gets a private Python 3.10 and the libraries of requirements.txt
#   3. runs all experiments
# To remove it all later, delete this folder. Progress is saved in logs/mac_run.log
[ -z "$KEEP_AWAKE" ] && command -v caffeinate >/dev/null && KEEP_AWAKE=1 exec caffeinate -i "$0"
cd "$(dirname "$0")" || exit 1
RT="$PWD/.runtime"
mkdir -p "$RT" logs results
exec > >(tee logs/mac_run.log) 2>&1
set -e -o pipefail
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 LC_ALL=en_US.UTF-8
export MODEL_NAME="${MODEL_NAME:-llama3.2:3b}"
OLLAMA_VERSION=0.40.26
OLLAMA_SHA=9398294c675959cbe0e01aa87682dc01efd36a38d307eaa7ce1ba4bae040ab3c
API=http://127.0.0.1:11434
SERVER_PID=""

finish() {
  code=$?
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
  if [ $code -eq 0 ]; then echo finished > logs/STATUS; echo; echo "ALL DONE. You can close this window."
  else echo "failed $code" > logs/STATUS; echo; echo "STOPPED WITH AN ERROR (code $code). Claude can read logs/mac_run.log"; fi
}
trap finish EXIT
echo running > logs/STATUS

echo "== 1/5 Computer =="
sw_vers; uname -m; echo "Memory: $(($(sysctl -n hw.memsize) / 1073741824)) GB"
FREE=$(df -g . | awk 'NR==2 {print $4}'); echo "Free disk: $FREE GB"
[ "$FREE" -ge 8 ] || { echo "At least 8 GB of free disk space is needed."; exit 1; }

echo "== 2/5 Ollama =="
if curl -fs "$API/api/version" >/dev/null; then
  echo "Ollama is already running, using it."
  OLLAMA=$(command -v ollama || echo /Applications/Ollama.app/Contents/Resources/ollama)
else
  OLLAMA=$(command -v ollama || true)
  if [ -z "$OLLAMA" ]; then
    if [ ! -d "$RT/ollama" ]; then
      echo "Downloading Ollama $OLLAMA_VERSION ..."
      curl -fL --retry 3 -o "$RT/ollama.tgz" \
        "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-darwin.tgz"
      echo "$OLLAMA_SHA  $RT/ollama.tgz" | shasum -a 256 -c -
      mkdir -p "$RT/ollama.part" && tar -xzf "$RT/ollama.tgz" -C "$RT/ollama.part"
      mv "$RT/ollama.part" "$RT/ollama"
    fi
    OLLAMA=$(find "$RT/ollama" -type f -name ollama | head -1)
    export OLLAMA_MODELS="$RT/models"
  fi
  "$OLLAMA" serve > logs/ollama_server.log 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 60); do curl -fs "$API/api/version" >/dev/null && break; sleep 1; done
fi
curl -fs "$API/api/version"; echo

echo "== 3/5 Model $MODEL_NAME (about 2 GB the first time) =="
if (: > /dev/tty) 2>/dev/null; then "$OLLAMA" pull "$MODEL_NAME" > /dev/tty 2>&1
else "$OLLAMA" pull "$MODEL_NAME" > /dev/null 2>&1; fi
echo "Model is ready."

echo "== 4/5 Python 3.10 and libraries =="
if [ ! -f "$RT/libraries_ok" ]; then
  python3 -m venv "$RT/boot"
  "$RT/boot/bin/python" -m pip install -q uv
  export UV_PYTHON_INSTALL_DIR="$RT/python" UV_CACHE_DIR="$RT/uv-cache"
  "$RT/boot/bin/uv" venv --quiet --clear --python 3.10 venv
  "$RT/boot/bin/uv" pip install --quiet --python venv/bin/python -r requirements.txt
  touch "$RT/libraries_ok"
fi
venv/bin/python -V

echo "== 5/5 Experiments =="
bash run_all.sh
