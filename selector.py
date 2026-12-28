"""Nearest-dataset recommendations for the frozen Phase 4 hardware profiles."""

import math
from statistics import median
from time import perf_counter

import numpy as np

from meta_features import MODELS, meta_features

FEATURES = ["rows", "features", "missing_share", "categorical_share",
            "cardinality_mean", "cardinality_median", "cardinality_max",
            "classes", "minority_share"]
K = 5
BUDGETS = (0.1, 1.0, 6.0)
LIMITS = dict(train_rows=10000, encoded_features=500, classes=10)


def fit_selector(history):
    """Store standardized reference profiles once per dataset, plus complete outcomes."""
    profiles = history.drop_duplicates("dataset_id").set_index("dataset_id")
    values = profiles[FEATURES].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite training profiles")
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale == 0] = 1
    candidates = {}
    complete = history.available & history.eligible & history.completed_folds.eq(3)
    for model, rows in history[complete].groupby("model"):
        candidates[model] = dict(
            device=rows.device.iloc[0], hardware=rows.hardware.iloc[0],
            config_id=rows.config_id.iloc[0],
            indices=profiles.index.get_indexer(rows.dataset_id).tolist(),
            scores=rows.mean_balanced_accuracy.tolist(),
            times=rows.median_total_s.tolist(),
        )
    return dict(features=FEATURES, k=K, limits=LIMITS, center=center.tolist(),
                scale=scale.tolist(), dataset_ids=profiles.index.tolist(),
                profiles=((values - center) / scale).tolist(), candidates=candidates)


def describe(features, target):
    profile = meta_features(features, target)
    # Full-input width is a conservative upper bound on training-fold one-hot width.
    categories = features.select_dtypes(exclude="number")
    width = features.shape[1] - categories.shape[1] + categories.nunique().sum()
    return profile, int(width)


def allowed_models(profile, width, gpu, limits):
    allowed = set(MODELS) - {"tabpfn"}
    if (gpu and profile["rows"] - profile["rows"] // 3 <= limits["train_rows"]
            and width <= limits["encoded_features"] and profile["classes"] <= limits["classes"]):
        allowed.add("tabpfn")
    return allowed


def predict(selector, profile, allowed):
    values = np.array([profile[name] for name in selector["features"]])
    query = (values - selector["center"]) / selector["scale"]
    distances = np.linalg.norm(np.asarray(selector["profiles"]) - query, axis=1)
    predictions = []
    for model, data in selector["candidates"].items():
        if model not in allowed:
            continue
        nearest = np.argsort(distances[data["indices"]], kind="stable")[:selector["k"]]
        if not len(nearest):
            continue
        predictions.append(dict(
            model=model, device=data["device"], hardware=data["hardware"],
            score=float(np.mean([data["scores"][i] for i in nearest])),
            time_s=median(data["times"][i] for i in nearest),
            neighbors=[selector["dataset_ids"][data["indices"][i]] for i in nearest],
        ))
    return sorted(predictions, key=lambda p: (-p["score"], p["time_s"], p["model"]))


def rank(predictions, budget, overhead):
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Budget must be positive and finite")
    if not predictions:
        return [], "No supported candidate with complete training evidence"
    choices = [p for p in predictions if p["time_s"] + overhead <= budget]
    return choices[:3], "" if choices else "No predicted runtime fits after overhead"


def timed_predictions(selector, features, target, gpu):
    start = perf_counter()
    profile, width = describe(features, target)
    allowed = allowed_models(profile, width, gpu, selector["limits"])
    predictions = predict(selector, profile, allowed)
    return predictions, allowed, perf_counter() - start


def recommend(selector, features, target, budget, gpu=False):
    predictions, _, overhead = timed_predictions(selector, features, target, gpu)
    choices, reason = rank(predictions, budget, overhead)
    return dict(choices=choices, reason=reason, overhead_s=overhead)
