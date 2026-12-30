"""Nearest-dataset recommendations for the frozen Phase 4 hardware profiles."""

import math
from statistics import median
from time import perf_counter

import numpy as np

FEATURES = ["rows", "features", "missing_share", "categorical_share",
            "cardinality_mean", "cardinality_median", "cardinality_max",
            "classes", "minority_share"]
K = 5
BUDGETS = (0.1, 1.0, 6.0)
LIMITS = dict(train_rows=10000, encoded_features=500, classes=10)


def describe(features, target):
    """Profile the labeled input before any candidate-specific transformation."""
    counts = features.nunique(dropna=True)
    categorical = features.select_dtypes(exclude="number").columns
    shares = target.value_counts(normalize=True)
    profile = dict(
        rows=len(features),
        features=features.shape[1],
        missing_share=float(features.isna().mean().mean()),
        categorical_share=len(categorical) / features.shape[1],
        cardinality_mean=float(counts.mean()),
        cardinality_median=float(counts.median()),
        cardinality_max=int(counts.max()),
        classes=int((shares > 0).sum()),
        minority_share=float(shares[shares > 0].min()),
    )
    # Full-input width bounds the one-hot width of any training fold.
    width = features.shape[1] - len(categorical) + counts.loc[categorical].sum()
    return profile, int(width)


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


def allowed_models(profile, width, gpu, selector):
    allowed = {name for name, config in selector["candidates"].items()
               if gpu or config["device"] == "cpu"}
    limits = selector["limits"]
    if (profile["rows"] - profile["rows"] // 3 > limits["train_rows"]
            or width > limits["encoded_features"] or profile["classes"] > limits["classes"]):
        allowed.discard("tabpfn")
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
        times = [data["times"][i] for i in nearest]
        predictions.append(dict(
            model=model, device=data["device"], hardware=data["hardware"],
            score=float(np.mean([data["scores"][i] for i in nearest])),
            time_s=median(times), neighbor_times=times,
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
    allowed = allowed_models(profile, width, gpu, selector)
    predictions = predict(selector, profile, allowed)
    return predictions, allowed, perf_counter() - start, profile


def recommend(selector, features, target, budget, gpu=False):
    predictions, _, overhead, profile = timed_predictions(selector, features, target, gpu)
    choices, reason = rank(predictions, budget, overhead)
    for choice in choices:
        choice["neighbors_over_budget"] = sum(
            t + overhead > budget for t in choice.pop("neighbor_times")
        )
    return dict(choices=choices, reason=reason, overhead_s=overhead, profile=profile)
