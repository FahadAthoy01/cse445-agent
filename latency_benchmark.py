# latency_benchmark.py
# LLM latency inside WSL2: load time, time to first token, tokens per second.
#   python latency_benchmark.py                                  (llama3.2:3b)
#   python latency_benchmark.py --models llama3.2:3b phi3        (compare models)
import argparse
import json
import os
import statistics as st
import time

import requests

from react_agent import MODEL_NAME, SYSTEM_PROMPT, save_json

BASE = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
PROMPTS = {
    "short": "In one sentence, what is overfitting?",
    "medium": "Explain in about 100 words how a random forest reduces variance.",
    "agent": SYSTEM_PROMPT + "\nUser Query: How many features does the wine dataset have?\n",
}


def one_run(model, prompt, tag):
    """One streamed request. The tag at the start stops Ollama from reusing the
    cached prompt, so the prompt really is processed every time."""
    body = {"model": model, "prompt": f"[run {tag}]\n{prompt}", "stream": True, "keep_alive": "30m",
            "options": {"temperature": 0.1, "seed": 42, "num_ctx": 8192, "num_predict": 150,
                        "stop": ["Observation:"]}}
    start, first, last = time.perf_counter(), None, {}
    with requests.post(f"{BASE}/api/generate", json=body, stream=True, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                last = json.loads(line)
                if first is None and last.get("response"):
                    first = time.perf_counter() - start
    total = time.perf_counter() - start
    return {"ttft": first or total, "total": total, "load": last.get("load_duration", 0) / 1e9,
            "prompt_tokens": last.get("prompt_eval_count", 0),
            "output_tokens": last.get("eval_count", 0),
            "prompt_tps": last.get("prompt_eval_count", 0) / max(last.get("prompt_eval_duration", 0) / 1e9, 1e-9),
            "tps": last.get("eval_count", 0) / max(last.get("eval_duration", 0) / 1e9, 1e-9)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[MODEL_NAME])
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    results = []
    for model in a.models:
        # Unload the model first, so that the first call shows the cold start.
        requests.post(f"{BASE}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        time.sleep(3)
        cold = one_run(model, "Say OK.", "cold")
        print(f"\n{model}: cold start (loading the model) = {cold['load']:.2f} s")
        print(f"{'prompt':<8}{'in tok':>8}{'TTFT s':>16}{'tokens/s':>16}{'total s':>16}")
        for name, prompt in PROMPTS.items():
            runs = [one_run(model, prompt, f"{name}{i}") for i in range(a.runs)]
            row = {"model": model, "prompt": name, "runs": a.runs, "cold_load_s": round(cold["load"], 2),
                   "prompt_tokens": round(st.mean(r["prompt_tokens"] for r in runs))}
            for k in ("ttft", "tps", "total", "prompt_tps"):
                v = [r[k] for r in runs]
                row[k] = round(st.mean(v), 2)
                row[k + "_std"] = round(st.stdev(v), 2) if len(v) > 1 else 0.0
            results.append(row)
            print(f"{name:<8}{row['prompt_tokens']:>8}" + "".join(
                f"{row[k]:>9.2f} ± {row[k + '_std']:<4.2f}" for k in ("ttft", "tps", "total")))
    save_json("results/latency.json", results)
