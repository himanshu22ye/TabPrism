"""Run the three CUDA boosting configurations against the frozen folds."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from benchmark import (PARAMS, PILOT_IDS, ROOT, checksum, classifier, cohort_ids,
                       completed, load_dataset, preprocessing, save, valid_metrics)

GPU_PARAMS = {
    "xgboost_gpu": dict(device="cuda:0", tree_method="hist"),
    "catboost_gpu": dict(task_type="GPU", devices="0", gpu_ram_part=0.5),
    "lightgbm_gpu": dict(device_type="cuda", gpu_device_id=0),
}


def pins():
    return dict(line.split("==") for line in (ROOT / "requirements-boost.txt").read_text().splitlines())


def profile(model, hardware, cuda):
    base = model.removesuffix("_gpu")
    config = dict(params={**PARAMS[base], **GPU_PARAMS[model]}, versions=pins(),
                  device="cuda", hardware=hardware, cuda=cuda, threads=1, preprocessing="v1",
                  runner_sha256=checksum(Path(__file__)))
    config["config_id"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    return config


def verify_device(model, estimator):
    if model == "xgboost_gpu":
        cfg = json.loads(estimator.get_booster().save_config())
        active = cfg["learner"]["generic_param"]["device"] == "cuda:0"
    elif model == "catboost_gpu":
        active = estimator.get_all_params()["task_type"] == "GPU"
    else:
        active = "[device_type: cuda]" in estimator.booster_.model_to_string()
    if not active:
        raise RuntimeError(f"GPU training not confirmed for {model}")


def measure(model, features, target, validation):
    import torch

    base = model.removesuffix("_gpu")
    estimator = classifier(base).set_params(**GPU_PARAMS[model])
    train, test = features.loc[~validation], features.loc[validation]
    transform = preprocessing(train, base)
    labels = LabelEncoder()
    with threadpool_limits(limits=1):
        torch.cuda.synchronize()
        start = perf_counter()
        estimator.fit(transform.fit_transform(train), labels.fit_transform(target.loc[~validation]))
        torch.cuda.synchronize()
        fitted = perf_counter()
        predictions = estimator.predict(transform.transform(test))
        predicted = labels.inverse_transform(predictions.reshape(-1).astype(int))
        torch.cuda.synchronize()
        finished = perf_counter()
    verify_device(model, estimator)
    score = float(balanced_accuracy_score(target.loc[validation], predicted))
    return dict(score=score, fit_s=fitted - start, predict_s=finished - fitted)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "Tesla T4":
        raise RuntimeError("Select a T4 runtime")
    for name, expected in pins().items():
        if version(name).split("+")[0] != expected:
            raise RuntimeError(f"Expected {name}=={expected}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / "configs/datasets.csv").set_index("dataset_id")
    configs = {m: profile(m, torch.cuda.get_device_name(), torch.version.cuda) for m in GPU_PARAMS}
    for dataset_id in cohort_ids() if args.cohort else PILOT_IDS:
        record = dict(manifest.loc[dataset_id], dataset_id=dataset_id)
        features, target, folds = load_dataset(record)
        for model, config in configs.items():
            for fold in range(3):
                validation = folds == fold
                key = dict(dataset_id=dataset_id, model=model, fold=fold,
                           checksum=record["checksum"], n_validation=int(validation.sum()), **config)
                path = args.output / f"{dataset_id}_{model}_{fold}.json"
                if completed(path, dict(key, gpu_verified=True), retry_failed=True):
                    continue
                try:
                    metrics = measure(model, features, target, validation)
                    if not valid_metrics(metrics):
                        raise ValueError("Invalid score or timing")
                except Exception as error:
                    save(path, dict(key, status="failed", error=str(error), gpu_verified=False))
                    raise
                save(path, dict(key, **metrics, status="success", error="", gpu_verified=True))
        print(dataset_id, "complete", flush=True)


if __name__ == "__main__":
    main()
