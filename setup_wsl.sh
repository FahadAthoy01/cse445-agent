#!/usr/bin/env bash
# Run once inside Ubuntu (WSL2):  bash setup_wsl.sh
set -e
cd "$(dirname "$0")"
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip curl zstd git
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
# The installer normally starts Ollama as a service. Start it by hand only if needed.
curl -s http://127.0.0.1:11434/api/version >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 &)
sleep 5
ollama pull "${MODEL_NAME:-llama3.2:3b}"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
if command -v nvidia-smi >/dev/null; then
  pip install -r requirements.txt                       # PyTorch with CUDA
else                                                    # smaller CPU-only PyTorch
  pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu \
    || echo "CPU build not found, using the normal build"
  pip install -r requirements.txt
fi
python check_env.py
