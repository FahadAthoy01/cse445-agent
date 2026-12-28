#!/usr/bin/env bash
# Runs everything and saves logs/ and results/ :  bash run_all.sh
set -e -o pipefail
cd "$(dirname "$0")"
source venv/bin/activate
mkdir -p logs results
python -m unittest discover -s tests
python qlearning_gridworld.py       | tee results/problem1_output.txt
python check_env.py                 | tee logs/environment.log
python latency_benchmark.py         | tee logs/latency.log
python tool_experiments.py          | tee logs/tool_experiments.log
python benchmark_runner.py --direct | tee logs/benchmark_direct.log
python react_agent.py --demo all        # traces 1 to 5
python benchmark_runner.py              # trace 6: the agent runs the benchmark
echo "Finished. Look at logs/ and results/"
