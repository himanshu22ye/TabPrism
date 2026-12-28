"""Run the CPU pilot by default, or select --model tabpfn on CUDA."""

import argparse
import hashlib
import json
import math
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from data_preparation import PILOT_IDS, ROOT, checksum, cohort_ids, make_folds, verify_folds

RUNS = ROOT / "results" / "runs"
CHECKPOINT = ROOT / "tabpfn-v2-classifier.ckpt"
CHECKPOINT_SHA = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
TABPFN = dict(n_estimators=4, random_state=42, device="cuda", n_jobs=1)


class UnsupportedInput(ValueError):
    pass


PARAMS = {
    "logistic": dict(max_iter=1000, random_state=42),
    "forest": dict(n_estimators=100, random_state=42, n_jobs=1),
    "catboost": dict(iterations=100, random_seed=42, thread_count=1,
                     task_type="CPU", verbose=False, allow_writing_files=False),
    "lightgbm": dict(n_estimators=100, random_state=42, n_jobs=1,
                     device_type="cpu", verbosity=-1),
    "xgboost": dict(n_estimators=100, random_state=42, n_jobs=1, device="cpu"),
}


def configuration(model):
    packages = ["numpy", "pandas", "scikit-learn", "scipy"]
    if model == "tabpfn":
        packages.extend(["tabpfn", "torch", "pyarrow"])
    elif model not in ("logistic", "forest"):
        packages.append(model)
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    if model == "tabpfn":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime in Colab")
        if checksum(CHECKPOINT) != CHECKPOINT_SHA:
            raise ValueError("TabPFN checkpoint checksum mismatch")
        profile = dict(params=TABPFN, versions=versions, preprocessing="v1",
                       device="cuda", threads=1, hardware=torch.cuda.get_device_name(),
                       cuda=torch.version.cuda, checkpoint_sha256=CHECKPOINT_SHA,
                       runner_sha256=checksum(Path(__file__)))
    else:
        profile = dict(params=PARAMS[model], versions=versions, preprocessing="v1",
                       device="cpu", threads=1, hardware=platform.processor())
    encoded = json.dumps(profile, sort_keys=True).encode()
    profile["config_id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return profile


def classifier(model):
    if model == "tabpfn":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(model_path=str(CHECKPOINT), **TABPFN)
    if model == "logistic":
        return LogisticRegression(**PARAMS[model])
    if model == "forest":
        return RandomForestClassifier(**PARAMS[model])
    if model == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**PARAMS[model])
    if model == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**PARAMS[model])
    from xgboost import XGBClassifier
    return XGBClassifier(**PARAMS[model])


def preprocessing(features, model):
    numeric = features.select_dtypes(include="number").columns
    categorical = features.columns.difference(numeric)
    numbers = SimpleImputer(strategy="median")
    if model == "logistic":
        numbers = make_pipeline(numbers, StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer([("num", numbers, numeric), ("cat", categories, categorical)])


def load_dataset(record):
    dataset_id = record["dataset_id"]
    path = ROOT / "data" / "prepared" / f"{dataset_id}.parquet"
    if record["status"] != "eligible" or checksum(path) != record["checksum"]:
        raise ValueError(f"Unverified dataset {dataset_id}")
    data = pd.read_parquet(path)
    folds = pd.read_csv(ROOT / "data" / "splits" / f"{dataset_id}.csv")
    target = data.pop(record["target"])
    verify_folds(target, folds)
    if not data.pop("row_id").equals(folds["row_id"]):
        raise ValueError("Prepared row IDs changed")
    if not folds.equals(make_folds(target)):
        raise ValueError("Saved folds differ from seed-42 splits")
    return data, target, folds["validation_fold"]


def evaluate(model, features, target, validation):
    train = features.loc[~validation]
    test = features.loc[validation]
    estimator = classifier(model)
    transform = preprocessing(train, model)
    labels = LabelEncoder()
    gpu = model == "tabpfn"
    if gpu:
        import torch
        torch.cuda.synchronize()
    with threadpool_limits(limits=1):
        start = perf_counter()
        train_values = transform.fit_transform(train)
        train_labels = labels.fit_transform(target.loc[~validation])
        if gpu:
            if len(train) > 10000 or train_values.shape[1] > 500 or len(labels.classes_) > 10:
                raise UnsupportedInput("TabPFN v2 pilot limits exceeded")
        estimator.fit(train_values, train_labels)
        if gpu:
            torch.cuda.synchronize()
        fitted = perf_counter()
        predictions = estimator.predict(transform.transform(test))
        predicted = labels.inverse_transform(predictions.reshape(-1).astype(int))
        if gpu:
            torch.cuda.synchronize()
        finished = perf_counter()
    score = float(balanced_accuracy_score(target.loc[validation], predicted))
    return dict(score=score, fit_s=fitted - start, predict_s=finished - fitted)


def valid_metrics(result):
    for field in ("score", "fit_s", "predict_s"):
        value = result.get(field)
        if type(value) not in (int, float) or not math.isfinite(value):
            return False
    return 0 <= result["score"] <= 1 and min(result["fit_s"], result["predict_s"]) > 0


def completed(path, key, retry_failed=False):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    if not isinstance(result, dict) or any(result.get(k) != v for k, v in key.items()):
        return False
    if result.get("status") == "success":
        return valid_metrics(result) and result.get("error") == ""
    if retry_failed:
        return False
    return result.get("status") in ("failed", "unsupported") and bool(result.get("error"))


def save(path, result):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)

    Path(file.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=int, nargs="+", help="Run a batch of dataset IDs")
    parser.add_argument("--cohort", action="store_true", help="Use the frozen 40 datasets")
    parser.add_argument("--model", choices=[*PARAMS, "tabpfn"])
    parser.add_argument("--output", type=Path, default=RUNS)
    parser.add_argument("--fold", type=int, choices=range(3))
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry failed and unsupported runs, keeping valid successes")
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT / "configs" / "datasets.csv").set_index("dataset_id")
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    counts = dict(success=0, failed=0, unsupported=0, skipped=0)
    models = [args.model] if args.model else PARAMS
    profiles = {model: configuration(model) for model in models}
    ids = cohort_ids() if args.cohort else PILOT_IDS
    if args.dataset and not set(args.dataset).issubset(ids):
        parser.error("Dataset outside selected cohort. Use --cohort for main runs.")
    for dataset_id in dict.fromkeys(args.dataset or ids):
        record = dict(manifest.loc[dataset_id], dataset_id=dataset_id)
        features, target, folds = load_dataset(record)
        for model, profile in profiles.items():
            for fold in range(3):
                if args.fold is not None and args.fold != fold:
                    continue
                validation = folds == fold
                digest = record["checksum"]
                key = dict(dataset_id=dataset_id, checksum=digest, model=model,
                           fold=fold, n_validation=int(validation.sum()), **profile)
                path = args.output / f"{dataset_id}_{model}_{fold}_{digest}_{key['config_id']}.json"
                if completed(path, key, args.retry_failed):
                    counts["skipped"] += 1
                    continue
                try:
                    metrics = evaluate(model, features, target, validation)
                    if not valid_metrics(metrics):
                        raise ValueError("Invalid score or timing")
                    result = dict(key, **metrics, status="success", error="")
                except Exception as error:
                    unsupported = isinstance(error, (ImportError, UnsupportedInput))
                    status = "unsupported" if unsupported else "failed"
                    result = dict(key, status=status, error=f"{type(error).__name__}: {error}",
                                  score=None, fit_s=None, predict_s=None)
                    print(dataset_id, model, fold, result["error"])
                save(path, result)
                counts[result["status"]] += 1
    print(counts, f"{perf_counter() - start:.3f}s")


if __name__ == "__main__":
    main()
