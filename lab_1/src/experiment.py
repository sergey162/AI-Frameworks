"""Два датасета, общий протокол, признаки и метрики лабораторной №1."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             average_precision_score, mean_absolute_error,
                             root_mean_squared_error, r2_score)

SEED = 42
CATEGORICAL = ["person_gender", "person_education", "person_home_ownership",
               "loan_intent", "previous_loan_defaults_on_file"]
LOAN_ENGINEERED = ["employment_age_ratio", "credit_history_age_ratio"]
STEEL_COMPOSITION = ["Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "Zr",
                     "P", "Si", "V", "Mo", "Co", "C", "Nb", "B", "Cr"]
STEEL_PROCESS = "processing_condition"
STEEL_TARGET = "yield_strength"
STEEL_PROCESS_PATTERNS = {
    "carburized": r"\b(?:pseudo)?carburi[sz]\w*",
    "quenched": r"\bquench\w*",
    "tempered": r"\btemper(?:ed|ing)?\b",
    "normalized": r"\bnormali[sz]\w*",
    "annealed": r"\banneal\w*",
    "cold_drawn": r"\bcold[\s-]+(?:drawn|draw(?:ing)?)\b",
}
DATASETS = {
    "classification": {
        "name": "Loan Approval Classification Data", "file": "loan_data.csv",
        "sha256": "67cca604cd71cbd605014f721d078d20d44d726d625945591450733535f9868a",
        "target": "loan_status", "excluded": ["loan_status", "loan_int_rate"],
        "protocol_id": "loan-v1-seed42-test20", "expected_shape": (45000, 14),
    },
    "regression": {
        "name": "A database of mechanical properties of steels", "file": "steel_properties.xlsx",
        "sha256": "eaa89971150cff2bd97d8a1fe20b21e908731fcf755b37155608b1200235b484",
        "target": STEEL_TARGET, "excluded": ["name", STEEL_TARGET],
        "protocol_id": "steel-v1-composition-groups-seed42-test20", "expected_shape": (3234, 21),
    },
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(lab, task):
    """Чтение исходного файла с проверкой SHA256; y не меняется."""
    spec = DATASETS[task]
    path = Path(lab) / "data" / "raw" / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Контрольная сумма {path.name} не совпала")
    if task == "classification":
        frame = pd.read_csv(path)
    else:
        rename = {"Name": "name", "Processing condition": STEEL_PROCESS,
                  "Yield strength (MPa)": STEEL_TARGET}
        frame = pd.read_excel(path, usecols=[*STEEL_COMPOSITION, *rename], engine="openpyxl")
        frame = frame.rename(columns=rename)
    if frame.shape != spec["expected_shape"]:
        raise ValueError(f"Неожиданная форма {path.name}: {frame.shape}")
    return frame


def steel_groups(X):
    """Объединяет записи одного химического состава независимо от обработки."""
    composition = pd.MultiIndex.from_frame(X[STEEL_COMPOSITION].round(6))
    return pd.Series(pd.factorize(composition)[0], index=X.index, name="group_id")


class TaskFeatures(TransformerMixin, BaseEstimator):
    """Детерминированные признаки: не используют y и статистики test."""
    def __init__(self, task="classification", mode="raw"):
        self.task = task
        self.mode = mode

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        result = X.copy()
        if self.task == "regression" and self.mode in ("raw_processing", "processing"):
            for feature, pattern in STEEL_PROCESS_PATTERNS.items():
                result[feature] = X[STEEL_PROCESS].str.contains(pattern, case=False, na=False).astype(int)
        if self.task == "classification" and self.mode in ("log", "engineered"):
            result["person_income"] = np.log1p(X["person_income"].clip(lower=0))
            if self.mode == "engineered":
                age = X["person_age"].clip(lower=1)
                result["employment_age_ratio"] = X["person_emp_exp"] / age
                result["credit_history_age_ratio"] = X["cb_person_cred_hist_length"] / age
        return result


def make_pipeline(X, task, mode="raw", estimator=None):
    if task == "regression":
        categorical = []
        numeric = STEEL_COMPOSITION
    else:
        categorical = [c for c in CATEGORICAL if c in X]
        numeric = [c for c in X if c not in categorical]
        if mode == "engineered":
            numeric += LOAN_ENGINEERED
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if mode not in ("raw", "raw_processing"):
        num_steps.append(("scale", StandardScaler()))
    transforms = [("numeric", Pipeline(num_steps), numeric)]
    if categorical:
        transforms.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), categorical))
    if task == "regression" and mode in ("raw_processing", "processing"):
        transforms.append(("processing", "passthrough", list(STEEL_PROCESS_PATTERNS)))
    preprocess = ColumnTransformer(transforms, sparse_threshold=0)
    if estimator is None:
        model_cls = KNeighborsClassifier if task == "classification" else KNeighborsRegressor
        estimator = model_cls(n_neighbors=5, algorithm="brute", n_jobs=1)
    return Pipeline([("features", TaskFeatures(task, mode)), ("preprocess", preprocess), ("model", estimator)])


def evaluate(task, truth, prediction, probabilities=None):
    if task == "classification":
        return {
            "f1": f1_score(truth, prediction, zero_division=0),
            "precision": precision_score(truth, prediction, zero_division=0),
            "recall": recall_score(truth, prediction, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(truth, prediction),
            "accuracy": accuracy_score(truth, prediction),
            "roc_auc": roc_auc_score(truth, probabilities),
            "average_precision": average_precision_score(truth, probabilities),
        }
    return {"mae": mean_absolute_error(truth, prediction),
            "rmse": root_mean_squared_error(truth, prediction),
            "r2": r2_score(truth, prediction)}
