# ml_tools.py
# CSE 445 Assignment 3, Problem 2: tools that the ReAct agent can call.
#
# Every tool returns a JSON string on success and RAISES an exception on
# failure. react_agent.py turns the exception into an Observation, so the LLM
# can read what went wrong and try again (self-healing, Task 2.3).
import copy
import json
import math
import os
import warnings
from typing import Annotated, List, Literal, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pydantic import BeforeValidator, Field, validate_call
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
DATASETS = {"iris": load_iris, "wine": load_wine,
            "breast_cancer": load_breast_cancer}

# Cross-validation results are stored here so that summary_table() can print
# measured numbers. The LLM never has to copy them by hand.
EXPERIMENT_LOG = {}


# ---------------------------------------------------------------- helpers
def _clean(value):
    """'Random Forest' -> 'random_forest'. Small LLMs often write names freely."""
    if not isinstance(value, str):
        return value
    v = value.lower().strip().replace("-", "_").replace(" ", "_")
    alias = {"svm": "svc", "mlp": "pytorch_mlp", "randomforest": "random_forest",
             "logisticregression": "logistic_regression",
             "decisiontree": "decision_tree", "breastcancer": "breast_cancer",
             "breast_cancer_wisconsin": "breast_cancer"}
    return alias.get(v, v)


def _as_list(value):
    """llama3.2:3b often writes a list as text: "[64, 32]" -> [64, 32]."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return [value] if isinstance(value, int) else value


Dataset = Annotated[Literal["iris", "wine", "breast_cancer"], BeforeValidator(_clean)]
SkModel = Annotated[Literal["decision_tree", "logistic_regression",
                            "random_forest", "svc"], BeforeValidator(_clean)]
AnyModel = Annotated[Literal["decision_tree", "logistic_regression", "random_forest",
                             "svc", "pytorch_mlp"], BeforeValidator(_clean)]


def get_device() -> torch.device:
    """CPU by default (tiny tables, repeatable). export AGENT_DEVICE=cuda for GPU."""
    want = os.environ.get("AGENT_DEVICE", "cpu")
    return torch.device("cuda" if want == "cuda" and torch.cuda.is_available() else "cpu")


def _folds(cv):
    """The same shuffled folds for every model, so the comparison is paired."""
    return StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)


def _sklearn_model(model_type):
    """Models that need scaling get a Pipeline: the scaler is fitted on the
    training folds only, so no information leaks from the test fold."""
    return {
        "decision_tree": lambda: DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(n_estimators=50, random_state=SEED),
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "svc": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
    }[model_type]()


def _check_loss(loss, lr):
    """Stop with a clear error when the loss is NaN or infinite."""
    if not math.isfinite(loss):
        raise FloatingPointError(f"Training loss became {loss} with lr={lr}.")


def _scores(dataset_name, y_true, y_pred):
    """Test accuracy and macro F1, plus malignant recall for breast_cancer."""
    out = {"test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
           "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}
    if dataset_name == "breast_cancer":   # class 0 = malignant: missing it is costly
        out["malignant_recall"] = round(float(recall_score(y_true, y_pred, pos_label=0)), 4)
    return out


# ---------------------------------------------------------------- baseline tools
@validate_call
def load_dataset_summary(dataset_name: Dataset) -> str:
    """Summary of a dataset: samples, features, classes, class counts, missing values."""
    data = DATASETS[dataset_name]()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    return json.dumps({
        "dataset": dataset_name,
        "n_samples": df.shape[0],
        "n_features": df.shape[1],
        "feature_names": [str(f) for f in data.feature_names][:8],
        "classes": {str(n): int((data.target == i).sum())
                    for i, n in enumerate(data.target_names)},
        "missing_values": int(df.isnull().sum().sum()),
    })


@validate_call
def train_sklearn_model(dataset_name: Dataset, model_type: SkModel,
                        test_size: Annotated[float, Field(gt=0, lt=1)] = 0.2) -> str:
    """Train one Scikit-Learn model. Gives test accuracy and 5-fold CV accuracy."""
    X, y = DATASETS[dataset_name](return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y)
    pred = _sklearn_model(model_type).fit(X_tr, y_tr).predict(X_te)
    cv = cross_val_score(_sklearn_model(model_type), X, y, cv=_folds(5))
    return json.dumps({"model": model_type, "dataset": dataset_name,
                       **_scores(dataset_name, y_te, pred),
                       "cv_mean_accuracy": round(float(cv.mean()), 4),
                       "cv_std": round(float(cv.std(ddof=1)), 4)})


def _fit_mlp(X_tr, y_tr, X_te, n_classes, hidden_dim=32, epochs=50, lr=0.01):
    """One-hidden-layer MLP, full-batch Adam. Returns (test predictions, loss)."""
    torch.manual_seed(SEED)
    device = get_device()
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-7   # training data only
    to_x = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32, device=device)
    X_t, y_t = to_x(X_tr), torch.tensor(y_tr, dtype=torch.long, device=device)
    model = nn.Sequential(nn.Linear(X_tr.shape[1], hidden_dim), nn.ReLU(),
                          nn.Linear(hidden_dim, n_classes)).to(device)
    criterion, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = criterion(model(X_t), y_t)
        _check_loss(loss.item(), lr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(to_x(X_te)).argmax(dim=1).cpu().numpy(), loss.item()


@validate_call
def train_pytorch_mlp(dataset_name: Dataset,
                      hidden_dim: Annotated[int, Field(ge=1, le=1024)] = 32,
                      epochs: Annotated[int, Field(ge=1, le=2000)] = 50,
                      lr: Annotated[float, Field(gt=0)] = 0.01) -> str:
    """Train a small PyTorch MLP (one hidden layer). Gives test accuracy."""
    X, y = DATASETS[dataset_name](return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    pred, loss = _fit_mlp(X_tr, y_tr, X_te, len(np.unique(y)), hidden_dim, epochs, lr)
    return json.dumps({"model": "pytorch_mlp", "dataset": dataset_name,
                       "hidden_dim": hidden_dim, "epochs": epochs,
                       "final_loss": round(loss, 4), **_scores(dataset_name, y_te, pred)})


# ---------------------------------------------------------------- Task 2.2 (1): tuning
PARAM_GRIDS = {
    "svc": {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.001, 0.01, 0.1],
            "model__kernel": ["rbf", "linear"]},
    "decision_tree": {"model__max_depth": [2, 3, 4, 6, None],
                      "model__min_samples_leaf": [1, 2, 5, 10],
                      "model__criterion": ["gini", "entropy"]},
}


@validate_call
def tune_hyperparameters(
        dataset_name: Dataset,
        model_type: Annotated[Literal["svc", "decision_tree"], BeforeValidator(_clean)],
        search: Annotated[Literal["grid", "random"], BeforeValidator(_clean)] = "grid",
        n_iter: Annotated[int, Field(ge=1, le=30)] = 12) -> str:
    """Tune an SVC (kernel SVM) or decision tree with GridSearchCV or RandomizedSearchCV."""
    X, y = DATASETS[dataset_name](return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    base = SVC() if model_type == "svc" else DecisionTreeClassifier(random_state=SEED)
    pipe = Pipeline([("scale", StandardScaler()), ("model", base)])
    grid = PARAM_GRIDS[model_type]
    if search == "grid":
        gs = GridSearchCV(pipe, grid, cv=_folds(5))
    else:
        gs = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=_folds(5), random_state=SEED)
    default_cv = cross_val_score(pipe, X_tr, y_tr, cv=_folds(5)).mean()
    gs.fit(X_tr, y_tr)                       # the test set is not touched here
    return json.dumps({
        "model": model_type, "dataset": dataset_name, "search": search,
        "candidates_tried": len(gs.cv_results_["params"]),
        "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
        "default_cv_accuracy": round(float(default_cv), 4),
        "best_cv_accuracy": round(float(gs.best_score_), 4),
        **_scores(dataset_name, y_te, gs.predict(X_te))})


# ---------------------------------------------------------------- Task 2.2 (2): PCA / SFS
@validate_call
def reduce_features(
        dataset_name: Dataset,
        method: Annotated[Literal["pca", "sfs"], BeforeValidator(_clean)] = "pca",
        n_components: Annotated[int, Field(ge=1)] = 5) -> str:
    """PCA or sequential forward selection (sfs) + logistic regression, against all features."""
    data = DATASETS[dataset_name]()
    X, y = data.data, data.target
    if n_components >= X.shape[1]:
        raise ValueError(f"n_components={n_components} must be smaller than the number "
                         f"of features, which is {X.shape[1]} for {dataset_name}.")
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    if method == "pca":
        reducer = PCA(n_components=n_components, random_state=SEED)
    else:
        reducer = SequentialFeatureSelector(clf, n_features_to_select=n_components,
                                            direction="forward", cv=3)
    pipe = Pipeline([("scale", StandardScaler()), ("reduce", reducer), ("model", clf)])
    # The reducer is inside the pipeline, so it is fitted again in every fold.
    reduced = cross_val_score(pipe, X, y, cv=_folds(5))
    full = cross_val_score(_sklearn_model("logistic_regression"), X, y, cv=_folds(5))
    out = {"dataset": dataset_name, "method": method,
           "features_before": X.shape[1], "features_after": n_components,
           "cv_accuracy_all_features": round(float(full.mean()), 4),
           "cv_accuracy_reduced": round(float(reduced.mean()), 4),
           "cv_std_reduced": round(float(reduced.std(ddof=1)), 4)}
    fitted = pipe.fit(X, y).named_steps["reduce"]
    if method == "pca":
        out["explained_variance"] = round(float(fitted.explained_variance_ratio_.sum()), 4)
    else:
        out["selected_features"] = [str(f) for f in
                                    np.array(data.feature_names)[fitted.get_support()]]
    return json.dumps(out)


# ---------------------------------------------------------------- Task 2.2 (3): deep net
class DeepClassifier(nn.Module):
    """[Linear -> BatchNorm1d -> ReLU -> Dropout] x L, then a Linear output layer."""

    def __init__(self, input_dim, hidden_dims, n_classes, dropout, use_batchnorm):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, n_classes))

    def forward(self, x):
        return self.net(x)


@validate_call
def train_deep_classifier(
        dataset_name: Dataset,
        hidden_dims: Annotated[List[Annotated[int, Field(ge=1, le=1024)]],
                               BeforeValidator(_as_list),
                               Field(min_length=1, max_length=6)] = [64, 32],
        dropout: Annotated[float, Field(ge=0, lt=1)] = 0.3,
        use_batchnorm: bool = True,
        lr: Annotated[float, Field(gt=0)] = 0.01,
        epochs: Annotated[int, Field(ge=1, le=1000)] = 100,
        optimizer: Annotated[Literal["adam", "sgd"], BeforeValidator(_clean)] = "adam",
        scheduler: Annotated[Literal["cosine", "step", "plateau", "none"],
                             BeforeValidator(_clean)] = "cosine",
        input_dim: Optional[int] = None) -> str:
    """Deep PyTorch net with BatchNorm1d, Dropout, L2 and a learning-rate scheduler.
    input_dim must equal the number of features; leave it out to set it automatically."""
    torch.manual_seed(SEED)
    device = get_device()
    X, y = DATASETS[dataset_name](return_X_y=True)
    # 60% train, 20% validation (choose the best epoch), 20% test (used once)
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                              random_state=SEED, stratify=y_tmp)
    scaler = StandardScaler().fit(X_tr)
    to_x = lambda a: torch.tensor(scaler.transform(a), dtype=torch.float32, device=device)
    to_y = lambda a: torch.tensor(a, dtype=torch.long, device=device)
    X_tr, X_va, X_te = to_x(X_tr), to_x(X_va), to_x(X_te)
    y_tr, y_va = to_y(y_tr), to_y(y_va)

    model = DeepClassifier(input_dim or X.shape[1], hidden_dims, len(np.unique(y)),
                           dropout, use_batchnorm).to(device)
    if optimizer == "adam":
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = {"cosine": lambda: optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs),
             "step": lambda: optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5),
             "plateau": lambda: optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5),
             "none": lambda: None}[scheduler]()
    criterion = nn.CrossEntropyLoss()

    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X_tr), device=device).split(32):
            if len(idx) < 2:            # BatchNorm1d needs at least 2 samples
                continue
            opt.zero_grad()
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            _check_loss(loss.item(), lr)
            loss.backward()
            opt.step()
        model.eval()                    # Dropout off, BatchNorm uses running averages
        with torch.no_grad():
            val_loss = criterion(model(X_va), y_va).item()
        _check_loss(val_loss, lr)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if scheduler == "plateau":
            sched.step(val_loss)
        elif sched is not None:
            sched.step()

    model.load_state_dict(best_state)
    with torch.no_grad():
        acc = lambda X_, y_: round((model(X_).argmax(1) == y_).float().mean().item(), 4)
        train_acc, val_acc = acc(X_tr, y_tr), acc(X_va, y_va)
        pred = model(X_te).argmax(1).cpu().numpy()
    return json.dumps({"model": "deep_classifier", "dataset": dataset_name,
                       "hidden_dims": hidden_dims, "dropout": dropout,
                       "batchnorm": use_batchnorm, "scheduler": scheduler,
                       "best_epoch": best_epoch, "best_val_loss": round(best_loss, 4),
                       "train_accuracy": train_acc, "val_accuracy": val_acc,
                       **_scores(dataset_name, y_te, pred)})


# ---------------------------------------------------------------- Task 2.3: benchmark tools
def cv_scores(dataset_name, model_type, splitter):
    """Accuracy of one model on each split of a CV splitter."""
    X, y = DATASETS[dataset_name](return_X_y=True)
    if model_type != "pytorch_mlp":
        return cross_val_score(_sklearn_model(model_type), X, y, cv=splitter)
    return np.array([accuracy_score(y[te], _fit_mlp(X[tr], y[tr], X[te], len(np.unique(y)))[0])
                     for tr, te in splitter.split(X, y)])


@validate_call
def cross_validate_model(dataset_name: Dataset, model_type: AnyModel,
                         cv: Annotated[int, Field(ge=2, le=10)] = 5) -> str:
    """k-fold cross-validation of one model. Saves the result for summary_table."""
    s = cv_scores(dataset_name, model_type, _folds(cv))
    mean, std = float(s.mean()), float(s.std(ddof=1))
    half = float(stats.t.ppf(0.975, cv - 1)) * std / math.sqrt(cv)
    row = {"dataset": dataset_name, "model": model_type, "cv_folds": cv,
           "mean_accuracy": round(mean, 4), "std": round(std, 4),
           "ci95": [round(mean - half, 4), round(min(1.0, mean + half), 4)]}
    EXPERIMENT_LOG[(dataset_name, model_type)] = row
    return json.dumps(row)


@validate_call
def summary_table() -> str:
    """Markdown table of all cross_validate_model results so far."""
    if not EXPERIMENT_LOG:
        raise ValueError("No results yet. Call cross_validate_model first.")
    lines = ["| Dataset | Model | CV accuracy (mean ± std) | 95% CI |", "|---|---|---|---|"]
    for r in sorted(EXPERIMENT_LOG.values(), key=lambda r: (r["dataset"], -r["mean_accuracy"])):
        lines.append(f"| {r['dataset']} | {r['model']} | {r['mean_accuracy']:.4f} ± "
                     f"{r['std']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] |")
    return "\n".join(lines)


AVAILABLE_TOOLS = {f.__name__: f for f in (
    load_dataset_summary, train_sklearn_model, train_pytorch_mlp,
    tune_hyperparameters, reduce_features, train_deep_classifier,
    cross_validate_model, summary_table)}
