# Autonomous Local LLM Machine Learning Agent (CSE 445, Assignment 3)

A ReAct agent that runs fully offline on the local computer. A local LLM (llama3.2:3b, served by Ollama)
reads a task in plain English, chooses machine learning tools, runs them, repairs failed
calls and writes the final answer.

Author: Md Fahad Islam Athoy, North South University

## Setup on a Mac

Double-click `START_ON_MAC.command`. It downloads Ollama, the model and Python 3.10 into this folder,
and runs everything. The submitted results were measured this way on macOS 27.3 (Apple M5, 16 GB),
because WSL2 exists only on Windows.

## Setup on Windows (WSL2)

1. In Windows PowerShell (administrator), then restart the PC:

   ```
   wsl --install -d Ubuntu-22.04
   ```

2. In Ubuntu, copy this folder into the Linux home folder and run the setup script:

   ```bash
   cp -r /mnt/c/Users/<your-windows-name>/Downloads/cse445_agent ~/
   cd ~/cse445_agent
   bash setup_wsl.sh
   ```

   The script installs Ollama, downloads llama3.2:3b (about 2 GB), creates `venv` and tests everything.
   This path has not been tested on a WSL2 computer yet.

## Run

```bash
bash run_all.sh                          # everything, saves logs/ and results/

source venv/bin/activate                 # or one part at a time
python react_agent.py                    # the breast_cancer task of the assignment
python react_agent.py --task "Which model is best on iris? Use cross-validation."
python benchmark_runner.py               # the agent runs 3 algorithms x 2 datasets
python benchmark_runner.py --direct      # same benchmark without the LLM + statistical tests
python latency_benchmark.py              # LLM speed
python -m unittest discover -s tests     # tests of the controller, no LLM needed
```

Another model: `ollama pull mistral`, then `MODEL_NAME=mistral python react_agent.py`.
PyTorch on the GPU: `AGENT_DEVICE=cuda python react_agent.py` (CPU is the default, so results repeat exactly).

## Files

| File | Purpose |
|---|---|
| `qlearning_gridworld.py` | Problem 1: Q-learning in a 2x2 GridWorld |
| `ml_tools.py` | 8 tools: summary, Scikit-Learn, MLP, tuning, PCA/SFS, deep net, cross-validation, table |
| `react_agent.py` | ReAct loop, parser, self-healing, answer check, logs |
| `benchmark_runner.py` | Agent benchmark and corrected paired t-test |
| `tool_experiments.py` | Repeats every tool result of the report |
| `latency_benchmark.py` | Time to first token and tokens per second |
| `check_env.py` | Checks the system, Ollama, the model and PyTorch |
| `tests/` | 19 unit tests with scripted replies in place of the LLM |
| `logs/`, `results/` | Agent traces and measured numbers (see `logs/README.md`) |

## Results

5-fold cross-validation accuracy, same folds for all models:

| Dataset | Logistic regression | Random forest | PyTorch MLP |
|---|---|---|---|
| wine | 0.9833 ± 0.0152 | 0.9775 ± 0.0238 | 0.9833 ± 0.0152 |
| breast_cancer | 0.9737 ± 0.0186 | 0.9543 ± 0.0168 | 0.9719 ± 0.0144 |

llama3.2:3b (Q4_K_M) wrote about 27 tokens per second. All six agent tasks were finished.

## Self-healing

A failed tool call becomes an Observation with the error type, message, hint and allowed parameters:

| Failure | Example | Hint for the agent |
|---|---|---|
| Shape mismatch | `input_dim=10` on wine | the data has 13 features, use `input_dim=13` |
| NaN loss | `lr=1000` with SGD | use a much smaller `lr`, for example 0.01 |
| Invalid parameter | `n_components=50` on wine | must be smaller than 13 |

The same failing call is not repeated, a Final Answer right after a failure is sent back, and
after 3 failures in a row the agent skips the step and reports it. Numbers in the Final Answer
must appear in an Observation.

## Problems

- `address already in use` from `ollama serve`: Ollama is already running as a service. This is fine.
- `NOT READY` from `check_env.py`: run `ollama serve &`, then `ollama pull llama3.2:3b`.
- Not enough memory: close other programs, or use `MODEL_NAME=llama3.2:1b` (faster, but it makes more mistakes).
