# react_agent.py
# CSE 445 Assignment 3, Problem 2: ReAct controller with self-healing.
#
#   python react_agent.py                  -> the breast_cancer task from the assignment
#   python react_agent.py --demo all       -> all demo tasks, one log file each
#   python react_agent.py --task "..."     -> your own task
import argparse
import ast
import inspect
import json
import os
import re
import time
from datetime import datetime

import requests
from pydantic import ValidationError

from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/generate"
MODEL_NAME = os.environ.get("MODEL_NAME", "llama3.2:3b")
MAX_FAILS = 3          # after 3 failures in a row the agent is told to move on, after 6 it stops

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step-by-step and invoking external tools.
Datasets: iris, wine, breast_cancer.

You have access to the following tools:
1. load_dataset_summary(dataset_name) -> samples, features, classes, missing values
2. train_sklearn_model(dataset_name, model_type, test_size=0.2) -> test and CV accuracy
   model_type: decision_tree, logistic_regression, random_forest, svc
3. train_pytorch_mlp(dataset_name, hidden_dim=32, epochs=50, lr=0.01) -> PyTorch test accuracy
4. tune_hyperparameters(dataset_name, model_type, search="grid") -> best parameters
   model_type: svc, decision_tree. search: grid, random
5. reduce_features(dataset_name, method="pca", n_components=5) -> accuracy with fewer features
   method: pca, sfs
6. train_deep_classifier(dataset_name, hidden_dims=[64, 32], dropout=0.3, lr=0.01, epochs=100,
   optimizer="adam", scheduler="cosine", input_dim=null) -> deep net with BatchNorm and Dropout
7. cross_validate_model(dataset_name, model_type, cv=5) -> CV mean, std and 95% CI
   model_type: decision_tree, logistic_regression, random_forest, svc, pytorch_mlp
8. summary_table() -> Markdown table of all cross_validate_model results

To use a tool, you MUST strictly use this format, with ONE action at a time:
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {"param_name": "value"}

Then stop and wait for the Observation. Never write an Observation yourself.
If an Observation has "status": "error", explain the cause in your Thought and call the
tool again with corrected arguments.

When you have gathered all necessary observations, format your output as:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response, using only numbers from the Observations.

Begin!
"""

DEMO_TASKS = {
    "1_single_tool": "How many samples, features and classes does the wine dataset have? "
                     "Are there missing values?",
    "2_reference": "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP "
                   "on it, compare their accuracies, and recommend the best model for clinical "
                   "screening.",
    "3_tuning_pca": "On the wine dataset, tune an SVC with grid search, then use PCA with 5 "
                    "components. Report the best parameters and say whether PCA helps.",
    "4_heal_shape": "Train the deep classifier on the wine dataset with input_dim=10 and "
                    "dropout=0.3. If it fails, fix the arguments and train it again. "
                    "Report the test accuracy.",
    "5_heal_nan": "Train the deep classifier on the breast_cancer dataset with optimizer=sgd "
                  "and lr=1000. If it fails, fix the arguments and train it again. "
                  "Report the test accuracy.",
}


# ---------------------------------------------------------------- LLM
def query_local_llm(prompt, stuck=0):
    """Send the prompt to Ollama. Returns (text, timing numbers). After failed or
    repeated calls the temperature goes up a little, so the model tries something new."""
    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False, "keep_alive": "30m",
               "options": {"temperature": min(0.1 + 0.2 * stuck, 0.7), "seed": 42 + stuck,
                           "num_ctx": 8192, "num_predict": 700, "stop": ["Observation:"]}}
    response = requests.post(OLLAMA_URL, json=payload, timeout=900)
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.text}")
    d = response.json()
    return d.get("response", ""), {
        "seconds": d.get("total_duration", 0) / 1e9,
        "output_tokens": d.get("eval_count", 0)}


# ---------------------------------------------------------------- parsing
# [*`]* also accepts Markdown such as **Action:** `tool_name`
ACTION_RE = re.compile(r"Action[*`]*\s*:[\s*`]*([A-Za-z_]\w*)")
INPUT_RE = re.compile(r"Action Input[*`]*\s*:")
FINAL_RE = re.compile(r"Final Answer[*`]*\s*:[*]*")


def parse_json_object(text):
    """Read the first {...} in text. Works for nested braces and lists, which the
    regex {.*?} of the baseline cuts too early. Also accepts Python style quotes."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no { } found after Action Input")
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except json.JSONDecodeError:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                return ast.literal_eval(text[start:i + 1])
        raise ValueError("the { } is not closed")


def parse_call_style(text):
    """Also accept  Action: tool(dataset_name="wine", cv=5)  with no Action Input line."""
    try:
        call = ast.parse("f" + text[:text.index(")") + 1].strip(), mode="eval").body
        return {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    except (ValueError, SyntaxError):
        return {}


def parse_llm_output(text):
    """Returns (kind, data, used_text). kind is 'action', 'final' or 'bad'.
    Whatever comes FIRST wins: if the model writes an action and then invents a
    Final Answer in the same reply, the action is run and the rest is cut off."""
    action, final = ACTION_RE.search(text), FINAL_RE.search(text)
    if final and (not action or final.start() < action.start()):
        return "final", text[final.end():].strip(), text
    if not action:
        return "bad", "Respond with Action/Action Input or Final Answer.", text
    name = action.group(1)
    inp = INPUT_RE.search(text, action.end())
    next_action = ACTION_RE.search(text, inp.end() if inp else action.end())
    end = min([len(text)] + [m.start() for m in (next_action, final) if m])
    try:
        args = parse_call_style(text[action.end():end])
        if inp and inp.end() <= end:
            given = parse_json_object(text[inp.end():end])
            if not isinstance(given, dict):
                raise ValueError("Action Input must be a JSON object")
            args = {**args, **given}
    except (ValueError, SyntaxError) as e:
        return "bad", f"Error parsing Action Input as JSON: {e}. " \
                      'Example: Action Input: {"dataset_name": "wine"}', text[:end]
    used = text[:end].rstrip()
    return "action", (name, args), re.sub(r"\n\s*Thought\s*:\s*$", "", used)


# ---------------------------------------------------------------- self-healing
def describe_error(tool_name, exc):
    """Turn an exception into an Observation that helps the LLM to repair the call."""
    if isinstance(exc, ValidationError):
        message = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    else:
        message = str(exc)
    low = message.lower()
    if "shapes cannot be multiplied" in low or "size mismatch" in low:
        hint = "Shape mismatch. The data has the number of columns shown before the x of the " \
               "second number in the first bracket. Remove input_dim or set it to that number."
        m = re.search(r"\(\d+x(\d+) and (\d+)x\d+\)", message)
        if m:
            hint = f"Shape mismatch: the data has {m.group(1)} features but the network " \
                   f"expects {m.group(2)}. Set input_dim to {m.group(1)} or leave it out."
    elif re.search(r"\b(nan|inf)\b", low):
        hint = "Training diverged. Use a much smaller lr, for example 0.01."
    else:
        hint = "Correct the parameter named in the message."
    params = [p for p in inspect.signature(AVAILABLE_TOOLS[tool_name]).parameters]
    return json.dumps({"status": "error", "tool": tool_name, "error_type": type(exc).__name__,
                       "message": message, "hint": hint, "allowed_parameters": params})


def ungrounded_numbers(answer, evidence):
    """Numbers with 2+ decimals in the answer that no Observation (or task) contains.
    The difference of two real numbers of the answer is also allowed."""
    seen = [float(n) for n in re.findall(r"\d+\.\d+|\d+", evidence)]

    def close(n, values):
        tol = 0.51 * 10 ** -len(n.split(".")[1])
        return any(abs(float(n) - v) <= tol or abs(float(n) - 100 * v) <= tol for v in values)

    numbers = re.findall(r"\d+\.\d{2,}", answer)
    real = [float(n) for n in numbers if close(n, seen)]
    differences = [abs(a - b) for a in real for b in real if a != b]
    return [n for n in numbers if not close(n, seen) and not close(n, differences)]


# ---------------------------------------------------------------- main loop
def run_agent_loop(user_query, max_iterations=12, name="task", llm=None, final_check=None,
                   log_dir="logs"):
    """Thought -> Action -> Observation until a Final Answer. Returns a summary dict."""
    llm = llm or query_local_llm
    lines = []

    def log(text):
        print(text)
        lines.append(text)

    log(f"Task: {user_query}\nModel: {MODEL_NAME}\nStart: {datetime.now():%Y-%m-%d %H:%M:%S}")
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    evidence, done_calls, failed_calls = user_query, {}, set()
    out = {"name": name, "model": MODEL_NAME, "status": "max_iterations", "steps": 0,
           "tool_calls": 0, "errors": 0, "recovered": 0, "llm_seconds": 0.0,
           "output_tokens": 0, "final_answer": ""}
    fails, rejected, last_call_failed, stuck = 0, 0, False, 0
    t0 = time.time()

    for step in range(1, max_iterations + 1):
        out["steps"] = step
        text, info = llm(prompt, stuck=stuck)
        out["llm_seconds"] += info["seconds"]
        out["output_tokens"] += info["output_tokens"]
        kind, data, used = parse_llm_output(text)
        repeated = False
        log(f"\n--- Step {step} ({info['seconds']:.1f} s, {info['output_tokens']} tokens) ---\n"
            f"{used.strip()}")
        prompt += used.rstrip() + "\n"

        if kind == "final":
            problem, limit = (final_check(data) if final_check else None), 4
            if not problem and last_call_failed:
                problem = "The last tool call failed. Correct the arguments and call it again."
            if not problem and out["tool_calls"] == 0:
                problem, limit = "You have not used any tool yet. Start with an Action.", 2
            bad = ungrounded_numbers(data, evidence)
            if not problem and bad:
                limit = 2
                problem = f"These numbers are not in any Observation: {', '.join(bad)}. " \
                          "Write the Final Answer again using only observed numbers."
            if problem and rejected < limit and step < max_iterations:
                rejected += 1
                observation = json.dumps({"status": "final_answer_rejected", "reason": problem})
            else:
                out["final_answer"] = data
                out["status"] = "completed" if not problem else "completed_with_warning"
                if problem:
                    log(f"[check] {problem}")
                break
        elif kind == "bad":
            out["errors"] += 1
            fails += 1
            prompt = prompt[:len(prompt) - len(used.rstrip()) - 1] + used.strip()[:400] + "\n"
            observation = json.dumps({"status": "error", "message": data})
        else:
            tool, args = data
            key = tool + json.dumps(args, sort_keys=True, default=str)
            out["tool_calls"] += 1
            if tool not in AVAILABLE_TOOLS:
                ok = False
                observation = json.dumps({
                    "status": "error", "message": f"Tool '{tool}' not recognized.",
                    "available_tools": list(AVAILABLE_TOOLS)})
            elif key in done_calls and tool != "summary_table":
                ok = repeated = True
                observation = "You already have this result, it is in an Observation above. " \
                              "Do not call this tool again. If the task is answered, write " \
                              "the Final Answer now."
            else:
                try:
                    observation, ok = AVAILABLE_TOOLS[tool](**args), True
                    done_calls[key] = observation
                except Exception as e:                      # any tool failure is recoverable
                    observation, ok = describe_error(tool, e), False
            last_call_failed = not ok
            if ok:
                if fails:
                    out["recovered"] += 1
                    log("[self-healing] success after "
                        f"{fails} failed attempt{'s' if fails > 1 else ''}")
                fails = 0
            else:
                out["errors"] += 1
                fails += 1
                if key in failed_calls:
                    observation += "\n(This exact call already failed. Change the arguments.)"
                failed_calls.add(key)
        stuck = 0 if kind == "action" and ok and not repeated else stuck + (kind != "final")
        if stuck >= 2 * MAX_FAILS:
            out["status"] = "failed"
            log(f"Observation: {observation}\n[stopped] {stuck} failed or repeated calls in a row")
            break
        if fails >= MAX_FAILS:
            observation += "\n(Too many failures in a row. Skip this step, say in the Final " \
                           "Answer that it failed, and continue with the rest.)"
            fails, last_call_failed = 0, False
        log(f"Observation: {observation}")
        if kind == "action" and not last_call_failed:
            evidence += "\n" + observation      # only real tool output counts as evidence
        prompt += f"Observation: {observation}\n"

    out["llm_seconds"] = round(out["llm_seconds"], 1)
    out["wall_seconds"] = round(time.time() - t0, 1)
    log(f"\n>>> Status: {out['status']} | steps {out['steps']} | tool calls {out['tool_calls']} | "
        f"errors {out['errors']} | recovered {out['recovered']} | "
        f"LLM time {out['llm_seconds']} s | total {out['wall_seconds']} s")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, f"trace_{name}.log"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return out


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", choices=["all", *DEMO_TASKS], help="run ready-made tasks")
    ap.add_argument("--task", help="your own task in plain English")
    a = ap.parse_args()
    if a.task:
        run_agent_loop(a.task, name="custom")
    else:
        names = list(DEMO_TASKS) if a.demo == "all" else [a.demo or "2_reference"]
        results = [run_agent_loop(DEMO_TASKS[n], name=n) for n in names]
        if a.demo == "all":
            save_json("results/traces.json", results)
