# check_env.py
# Task 2.1: show where the agent runs and that Ollama and PyTorch work. Saves results/environment.json
import os
import platform
import subprocess

import requests
import sklearn
import torch

from react_agent import MODEL_NAME, save_json

BASE = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


def read(path, key):
    try:
        for line in open(path, encoding="utf-8"):
            if line.startswith(key):
                return line.split("=" if "=" in line else ":", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "unknown"


kernel = platform.release()
is_mac = platform.system() == "Darwin"
is_wsl2 = "microsoft" in kernel.lower() and "wsl2" in kernel.lower()
if is_mac:
    os_name = f"macOS {platform.mac_ver()[0]}"
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                         capture_output=True, text=True).stdout.strip()
else:
    os_name, cpu = read("/etc/os-release", "PRETTY_NAME"), read("/proc/cpuinfo", "model name")
apple_gpu = is_mac and platform.machine() == "arm64"
env = {
    "os": os_name + (" on WSL2" if is_wsl2 else ""),
    "kernel": kernel,
    "is_wsl2": is_wsl2,
    "cpu": cpu,
    "cpu_threads": os.cpu_count(),
    "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
    "python": platform.python_version(),
    "pytorch": torch.__version__,
    "scikit_learn": sklearn.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
           else "Apple GPU (Metal)" if apple_gpu else "none",
}
try:
    env["ollama"] = requests.get(f"{BASE}/api/version", timeout=10).json()["version"]
    show = requests.post(f"{BASE}/api/show", json={"model": MODEL_NAME}, timeout=30).json()
    env["model"] = MODEL_NAME
    env["parameters"] = show["details"]["parameter_size"]
    env["quantization"] = show["details"]["quantization_level"]
    text = requests.post(f"{BASE}/api/generate", timeout=900, json={
        "model": MODEL_NAME, "prompt": "Reply with the single word READY.", "stream": False,
        "options": {"temperature": 0, "num_predict": 20}}).json()["response"]
    env["test_reply"] = text.strip()
    loaded = requests.get(f"{BASE}/api/ps", timeout=10).json().get("models", [])
    if loaded and (env["cuda_available"] or apple_gpu):
        env["model_on_gpu_percent"] = round(100 * loaded[0].get("size_vram", 0) / loaded[0]["size"])
except (requests.RequestException, KeyError) as e:
    env["ollama"] = f"NOT READY: {type(e).__name__}. Is 'ollama serve' running? " \
                    f"Did you run 'ollama pull {MODEL_NAME}'?"

for k, v in env.items():
    print(f"{k:<22}: {v}")
if not env["is_wsl2"]:
    print("\nNOTE: this is not WSL2. The report will say where it really ran.")
save_json("results/environment.json", env)
