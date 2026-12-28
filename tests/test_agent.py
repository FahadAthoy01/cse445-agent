# Unit tests for the controller. No LLM is needed: a scripted list of replies is
# used in place of the model, so these are tests and NOT agent execution logs.
#   python -m unittest discover -s tests -v
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ml_tools
from benchmark_runner import MODELS, SETS, check_answer, missing_runs
from react_agent import parse_llm_output, run_agent_loop, ungrounded_numbers


def scripted(replies):
    seen, it = [], iter(replies)

    def llm(prompt, stuck=0):
        seen.append(prompt)
        return next(it), {"seconds": 0.0, "output_tokens": 0}
    return llm, seen


def run(replies, **kw):
    llm, seen = scripted(replies)
    with redirect_stdout(StringIO()):
        out = run_agent_loop("test", llm=llm, log_dir=None, **kw)
    return out, seen


class TestParser(unittest.TestCase):
    def test_normal(self):
        kind, data, _ = parse_llm_output(
            'Thought: x\nAction: load_dataset_summary\nAction Input: {"dataset_name": "wine"}')
        self.assertEqual((kind, data), ("action", ("load_dataset_summary", {"dataset_name": "wine"})))

    def test_nested_and_markdown(self):
        for text in ('**Action:** `t`\n**Action Input:** ```json\n{"a": [1, 2], "b": {"c": 1}}\n```',
                     "Action: t\nAction Input: {'a': [1, 2], 'b': {'c': 1}}"):
            self.assertEqual(parse_llm_output(text)[1], ("t", {"a": [1, 2], "b": {"c": 1}}))

    def test_call_style(self):
        # Both styles were written by llama3.2:3b in the first real run
        for text in ('Action: t(dataset_name="wine", cv=5)',
                     'Action: t(dataset_name="wine", cv=5)\nAction Input: {"cv": 5}'):
            self.assertEqual(parse_llm_output(text)[1], ("t", {"dataset_name": "wine", "cv": 5}))

    def test_invented_answer_is_cut(self):
        kind, _, used = parse_llm_output('Action: t\nAction Input: {}\nFinal Answer: 99% accuracy')
        self.assertEqual(kind, "action")
        self.assertNotIn("99%", used)

    def test_only_first_action(self):
        _, data, used = parse_llm_output(
            'Action: a\nAction Input: {"x": 1}\nThought: y\nAction: b\nAction Input: {"x": 2}')
        self.assertEqual(data, ("a", {"x": 1}))
        self.assertNotIn("Action: b", used)

    def test_bad_json(self):
        self.assertEqual(parse_llm_output('Action: a\nAction Input: {"x": ')[0], "bad")
        self.assertEqual(parse_llm_output("hello")[0], "bad")


class TestHealing(unittest.TestCase):
    def call(self, tool, **args):
        return f"Thought: go\nAction: {tool}\nAction Input: {json.dumps(args)}"

    def heal(self, wrong, right, expected):
        out, seen = run([wrong, right, "Final Answer: done"])
        self.assertIn(expected, seen[1])
        self.assertEqual((out["status"], out["errors"], out["recovered"]), ("completed", 1, 1))

    def test_shape_mismatch(self):
        self.heal(self.call("train_deep_classifier", dataset_name="wine", input_dim=10, epochs=5),
                  self.call("train_deep_classifier", dataset_name="wine", input_dim=13, epochs=5),
                  "Set input_dim to 13")

    def test_list_written_as_text(self):
        for dims in ("[16, 8]", [16, 8], 16):
            out = json.loads(ml_tools.train_deep_classifier("wine", hidden_dims=dims, epochs=2))
            self.assertIsInstance(out["hidden_dims"], list)

    def test_stops_after_six_failures(self):
        bad = self.call("train_sklearn_model", dataset_name="mnist", model_type="svc")
        out, _ = run([bad] * 12)
        self.assertEqual((out["status"], out["steps"]), ("failed", 6))

    def test_nan_loss(self):
        bad = dict(dataset_name="wine", lr=1000, optimizer="sgd")
        self.heal(self.call("train_deep_classifier", **bad),
                  self.call("train_deep_classifier", **{**bad, "lr": 0.01}), "smaller lr")

    def test_invalid_parameter(self):
        self.heal(self.call("train_sklearn_model", dataset_name="wine", model="svc"),
                  self.call("train_sklearn_model", dataset_name="wine", model_type="svc"),
                  "allowed_parameters")
        self.heal(self.call("reduce_features", dataset_name="wine", n_components=50),
                  self.call("reduce_features", dataset_name="wine", n_components=5),
                  "must be smaller")

    def test_no_final_answer_right_after_a_failure(self):
        out, seen = run([self.call("train_sklearn_model", dataset_name="mnist", model_type="svc"),
                         "Final Answer: it is good",
                         self.call("train_sklearn_model", dataset_name="wine", model_type="svc"),
                         "Final Answer: done"])
        self.assertIn("last tool call failed", seen[2])
        self.assertEqual((out["status"], out["recovered"]), ("completed", 1))

    def test_unknown_tool(self):
        self.heal(self.call("train_xgboost", dataset_name="wine"),
                  self.call("load_dataset_summary", dataset_name="wine"), "not recognized")

    def test_gives_up_after_three_failures(self):
        out, seen = run([self.call("train_sklearn_model", dataset_name="mnist", model_type="svc")] * 3
                        + ["Final Answer: it failed"])
        self.assertIn("already failed", seen[2])
        self.assertIn("Skip this step", seen[3])
        self.assertEqual(out["recovered"], 0)


class TestFinalAnswer(unittest.TestCase):
    def test_invented_numbers(self):
        self.assertEqual(ungrounded_numbers("0.9561 or 95.61%, not 0.9999", "acc 0.9561"), ["0.9999"])
        out, seen = run(['Action: load_dataset_summary\nAction Input: {"dataset_name": "wine"}',
                         "Final Answer: accuracy 0.1234", "Final Answer: accuracy 0.1234",
                         "Final Answer: 178 samples"])
        self.assertIn("not in any Observation", seen[3])
        self.assertEqual(out["status"], "completed")

    def test_difference_is_allowed(self):
        self.assertEqual(ungrounded_numbers("0.9719 is 0.0176 above 0.9543", "0.9719 0.9543"), [])

    def test_repeated_call(self):
        call = 'Action: load_dataset_summary\nAction Input: {"dataset_name": "wine"}'
        _, seen = run([call, call, "Final Answer: 178 samples"])
        self.assertIn("You already have this result", seen[2])

    def test_answer_without_any_tool(self):
        out, seen = run(["Final Answer: random forest is best"] * 3)
        self.assertIn("not used any tool", seen[1])
        self.assertEqual(out["status"], "completed_with_warning")

    def test_benchmark_needs_all_runs(self):
        ml_tools.EXPERIMENT_LOG.clear()
        calls = [f'Action: cross_validate_model\nAction Input: {{"dataset_name": "{d}", '
                 f'"model_type": "{m}"}}' for d in SETS for m in MODELS]
        out, seen = run(calls[:5] + ["Final Answer: early"] + calls[5:]
                        + ["Action: summary_table\nAction Input: {}", "Final Answer: done"],
                        final_check=missing_runs)
        self.assertIn("pytorch_mlp on breast_cancer", seen[6])
        self.assertEqual((out["status"], len(ml_tools.EXPERIMENT_LOG)), ("completed", 6))
        table = ml_tools.summary_table()
        self.assertIn("explanation is missing", check_answer(table))
        self.assertIsNone(check_answer(table + "\n" + "word " * 30))
        self.assertIn("random_forest on breast_cancer is 0.9543",
                      check_answer(table.replace("0.9543", "0.9751")))


if __name__ == "__main__":
    unittest.main()
