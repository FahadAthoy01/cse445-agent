# benchmark_runner.py
# CSE 445 Assignment 3, Task 2.3: 3 algorithms x 2 datasets with cross-validation.
#
#   python benchmark_runner.py            -> the AGENT runs the benchmark, then it is checked
#   python benchmark_runner.py --direct   -> no LLM: reference values + statistical tests
import argparse
import itertools
import json
import math
import os

import numpy as np
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

import ml_tools
from react_agent import run_agent_loop, save_json

MODELS = ["logistic_regression", "random_forest", "pytorch_mlp"]
SETS = ["wine", "breast_cancer"]

BENCHMARK_PROMPT = (
    "Benchmark 3 algorithms (logistic_regression, random_forest, pytorch_mlp) on 2 datasets "
    "(wine, breast_cancer). Call cross_validate_model with cv=5 once for each of the 6 "
    "combinations. Then call summary_table. In the Final Answer, copy the Markdown table and "
    "explain which model is best on each dataset, looking at the mean, the std and the 95% CI.")


def missing_runs(answer=""):
    """The Final Answer is accepted only when all 6 experiments were really run."""
    left = [f"{m} on {d}" for d in SETS for m in MODELS if (d, m) not in ml_tools.EXPERIMENT_LOG]
    return f"These experiments are still missing: {', '.join(left)}." if left else None


def check_answer(answer):
    """All experiments done, every measured value in the answer, and an explanation?"""
    words = sum(len(ln.split()) for ln in answer.splitlines() if "|" not in ln)
    if missing_runs():
        return missing_runs()
    wrong = [f"{r['model']} on {r['dataset']} is {r['mean_accuracy']:.4f} with std {r['std']:.4f}"
             for r in ml_tools.EXPERIMENT_LOG.values()
             if f"{r['mean_accuracy']:.4f}" not in answer or f"{r['std']:.4f}" not in answer]
    if wrong:
        return f"Wrong or missing values. Measured: {'; '.join(wrong)}. Correct the table."
    if words < 25:
        return "The explanation is missing. Give the table again, then explain in 3 or 4 sentences " \
               "which model is best on each dataset, using the mean, the std and the 95% CI."
    return None


def run_direct():
    for d, m in itertools.product(SETS, MODELS):
        ml_tools.cross_validate_model(d, m)
    return ml_tools.summary_table()


def malignant_recall():
    """Breast cancer, 5-fold CV: how many of the 212 malignant cases each model finds.
    For screening this matters more than accuracy, because a miss is dangerous."""
    X, y = ml_tools.DATASETS["breast_cancer"](return_X_y=True)
    found = dict.fromkeys(MODELS, 0)
    for tr, te in ml_tools._folds(5).split(X, y):
        for m in MODELS:
            if m == "pytorch_mlp":
                pred = ml_tools._fit_mlp(X[tr], y[tr], X[te], 2)[0]
            else:
                pred = ml_tools._sklearn_model(m).fit(X[tr], y[tr]).predict(X[te])
            found[m] += int(((pred == 0) & (y[te] == 0)).sum())
    total = int((y == 0).sum())
    return {m: {"found": f, "total": total, "recall": round(f / total, 4)}
            for m, f in found.items()}


def corrected_t_test(a, b, test_train_ratio):
    """Nadeau-Bengio corrected paired t-test for repeated k-fold CV. The normal
    t-test is too optimistic, because the training sets of the folds overlap."""
    diff = a - b
    if np.allclose(diff, 0):
        return 0.0, 1.0
    t = diff.mean() / math.sqrt((1 / len(diff) + test_train_ratio) * diff.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), len(diff) - 1))


def statistical_analysis():
    """10 x 5-fold CV: 50 paired accuracies per model, then a test for every pair."""
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=ml_tools.SEED)
    result = {}
    for d in SETS:
        acc = {m: ml_tools.cv_scores(d, m, splitter) for m in MODELS}
        result[d] = {
            "models": {m: {"mean": round(float(s.mean()), 4), "std": round(float(s.std(ddof=1)), 4)}
                       for m, s in acc.items()},
            "pairs": []}
        for m1, m2 in itertools.combinations(MODELS, 2):
            t, p = corrected_t_test(acc[m1], acc[m2], test_train_ratio=1 / 4)
            result[d]["pairs"].append({
                "a": m1, "b": m2, "difference": round(float((acc[m1] - acc[m2]).mean()), 4),
                "t": round(t, 3), "p": round(p, 4)})
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true", help="do not use the LLM")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.direct:
        table = run_direct()
        print(table)
        analysis = statistical_analysis()
        for d, r in analysis.items():
            print(f"\n{d}: 10 x 5-fold CV")
            for m, s in r["models"].items():
                print(f"  {m:<20} {s['mean']:.4f} ± {s['std']:.4f}")
            for p in r["pairs"]:
                print(f"  {p['a']} - {p['b']}: difference {p['difference']:+.4f}, "
                      f"t = {p['t']:.3f}, p = {p['p']:.4f}")
        recall = malignant_recall()
        print("\nMalignant cases found (breast_cancer, 5-fold CV)")
        for m, r in recall.items():
            print(f"  {m:<20} {r['found']}/{r['total']} = {r['recall']:.4f}")
        save_json("results/benchmark_direct.json",
                  {"table": list(ml_tools.EXPERIMENT_LOG.values()), "statistics": analysis,
                   "malignant_recall": recall})
        with open("results/benchmark_table.md", "w", encoding="utf-8") as f:
            f.write(table + "\n")
    else:
        out = run_agent_loop(BENCHMARK_PROMPT, max_iterations=16, name="6_benchmark",
                             final_check=check_answer)
        # Check: does the agent's table hold the numbers that the tools measured?
        rows = list(ml_tools.EXPERIMENT_LOG.values())
        out["experiments_run"] = f"{len(SETS) * len(MODELS) - (missing_runs() or '').count(' on ')}/6"
        out["values_in_answer"] = "{}/{}".format(
            sum(f"{r['mean_accuracy']:.4f}" in out["final_answer"] for r in rows), len(rows))
        print(f"Experiments run: {out['experiments_run']} | measured means found in the "
              f"Final Answer: {out['values_in_answer']}")
        save_json("results/benchmark_agent.json", out)
        with open("results/benchmark_agent.md", "w", encoding="utf-8") as f:
            f.write(out["final_answer"] + "\n")
