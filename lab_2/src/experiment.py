"""Общий протокол с лабораторной №1 и Pipeline линейных моделей."""

import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from lab_1.src.experiment import (CATEGORICAL, DATASETS, LOAN_ENGINEERED, SEED,
                                  STEEL_COMPOSITION, STEEL_PROCESS_PATTERNS, TaskFeatures,
                                  evaluate, load_dataset, sha256, steel_groups)


def load_tasks(root):
    """Восстанавливаем общие разбиения №1 и проверяем группы составов."""
    lab = root / "lab_1"
    results = lab / "results" / "steel"
    protocol = json.loads((results / "protocol.json").read_text())
    tasks = {}
    for task, spec in DATASETS.items():
        raw = load_dataset(lab, task)
        data = raw.drop_duplicates()
        reference = protocol["datasets"][task]
        identity = (reference["protocol_id"], reference["target"], reference["dataset_sha"])
        if identity != (spec["protocol_id"], spec["target"], spec["sha256"]):
            raise ValueError(f"Изменился протокол {task}")
        path = results / reference["split_file"]
        split_sha = sha256(path)
        if split_sha != reference["split_sha"]:
            raise ValueError(f"Изменилось разбиение {task}")
        split = pd.read_csv(path)
        assert not split.row_id.duplicated().any()
        assert set(split.row_id) == set(data.index)
        assert set(split.split) == {"train", "test"}
        train = split.loc[split.split == "train", "row_id"].to_numpy()
        test = split.loc[split.split == "test", "row_id"].to_numpy()
        assert (len(train), len(test)) == (reference["n_train"], reference["n_test"])
        X, y = data.drop(columns=spec["excluded"]), data[spec["target"]]
        assert list(X.columns) == reference["features"]
        if task == "regression":
            groups = steel_groups(X)
        else:
            groups = pd.Series(X.index, index=X.index)
        np.testing.assert_array_equal(groups.loc[split.row_id], split.group_id)
        assert set(groups.loc[train]).isdisjoint(groups.loc[test])
        if task == "classification":
            folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X.loc[train], y.loc[train]))
        else:
            folds = list(GroupKFold(3).split(X.loc[train], y.loc[train], groups.loc[train]))
        for a, b in folds:
            assert set(groups.loc[train].iloc[a]).isdisjoint(groups.loc[train].iloc[b])
        tasks[task] = dict(X_train=X.loc[train], X_test=X.loc[test],
                           y_train=y.loc[train], y_test=y.loc[test], cv=folds,
                           split=split, spec=spec, split_sha=split_sha,
                           duplicates_removed=len(raw) - len(data))
    return tasks


def sklearn_model(task, **params):
    if task == "classification":
        return LogisticRegression(solver="newton-cholesky", max_iter=100, tol=1e-9, **params)
    alpha = params.pop("alpha", 0.0)
    return LinearRegression(**params) if alpha == 0 else Ridge(alpha=alpha, solver="svd", **params)


def make_pipeline(X, task, mode="scaled", estimator=None):
    steel = task == "regression"
    supported_modes = ("scaled", "processing", "polynomial") if steel else (
        "scaled", "log", "engineered", "polynomial",
    )
    if mode not in supported_modes:
        raise ValueError(f"Неизвестное представление {mode}")
    if steel:
        categorical = []
        numeric = STEEL_COMPOSITION
        feature_mode = "processing" if mode == "polynomial" else mode
    else:
        categorical = [column for column in CATEGORICAL if column in X]
        numeric = [column for column in X if column not in categorical]
        feature_mode = "engineered" if mode == "polynomial" else mode
        if feature_mode == "engineered":
            numeric += LOAN_ENGINEERED
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if mode == "polynomial":
        steps += [("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
                  ("rescale", StandardScaler())]
    transforms = [("numeric", Pipeline(steps), numeric)]
    if categorical:
        transforms.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if steel and feature_mode == "processing":
        transforms.append(("processing", "passthrough", list(STEEL_PROCESS_PATTERNS)))
    return Pipeline([
        ("features", TaskFeatures(task, feature_mode)),
        ("preprocess", ColumnTransformer(transforms, sparse_threshold=0)),
        ("model", sklearn_model(task) if estimator is None else estimator),
    ])
