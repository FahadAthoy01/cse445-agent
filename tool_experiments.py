# tool_experiments.py
# Runs the Task 2.2 tools directly (no LLM) with the settings used in the report,
# so that every number in the report tables can be reproduced.
import json

from ml_tools import AVAILABLE_TOOLS
from react_agent import save_json

RUNS = []
for d in ("wine", "breast_cancer"):
    RUNS += [("train_sklearn_model", dict(dataset_name=d, model_type="random_forest")),
             ("train_pytorch_mlp", dict(dataset_name=d))]
    RUNS += [("tune_hyperparameters", dict(dataset_name=d, model_type=m, search=s))
             for m in ("svc", "decision_tree") for s in ("grid", "random")]
    RUNS += [("reduce_features", dict(dataset_name=d, method="pca", n_components=k)) for k in (2, 5, 10)]
    RUNS += [("reduce_features", dict(dataset_name=d, method="sfs", n_components=5))]
    RUNS += [("train_deep_classifier", dict(dataset_name=d, use_batchnorm=b, dropout=p))
             for b, p in ((False, 0.0), (True, 0.0), (False, 0.3), (True, 0.3))]

if __name__ == "__main__":
    results = []
    for tool, args in RUNS:
        out = json.loads(AVAILABLE_TOOLS[tool](**args))
        print(f"{tool} {json.dumps(args)}\n    {json.dumps(out)}")
        results.append({"tool": tool, "args": args, "result": out})
    save_json("results/tools.json", results)
