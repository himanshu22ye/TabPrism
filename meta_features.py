"""Rebuild Phase 4 tables from frozen inputs, local CPU shards and a Colab export."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from gpu_boost import GPU_PARAMS, profile as boost_profile

from benchmark import (
    CHECKPOINT_SHA, PARAMS, PILOT_IDS, ROOT, RUNS, TABPFN, checksum,
    cohort_ids, configuration, load_dataset, valid_metrics,
)

RESULTS = ROOT / "results"
MODELS = [*PARAMS, "tabpfn"]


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


def meta_features(features, target):
    return describe(features, target)[0]


def gpu_records(path, boost=False):
    with ZipFile(path) as archive:
        info = json.loads(archive.read("pilot.json"))
        hashes = info["hashes"]
        files = ["configs/datasets.csv", "configs/main_sources.csv", "benchmark.py",
                 "data_preparation.py", "requirements-gpu.txt"]
        if boost:
            files.extend(["gpu_boost.py", "requirements-boost.txt"])
        for dataset_id in cohort_ids():
            files.extend([f"data/prepared/{dataset_id}.parquet", f"data/splits/{dataset_id}.csv"])
        for name in files:
            if hashes.get(name) != checksum(ROOT / name):
                raise ValueError(f"Colab input mismatch: {name}")
        return [json.loads(archive.read(item)) for item in archive.infolist()
                if item.filename.endswith(".json") and item.filename != "pilot.json"]


def gpu_profile(row):
    profile = dict(params=TABPFN, device="cuda", threads=1, preprocessing="v1",
                   hardware=row["hardware"], cuda=row["cuda"], versions=row["versions"],
                   checkpoint_sha256=CHECKPOINT_SHA, runner_sha256=checksum(ROOT / "benchmark.py"))
    pins = dict(line.split("==") for line in (ROOT / "requirements-gpu.txt").read_text().splitlines()
                if line and not line.startswith("threadpoolctl"))
    if not row["hardware"] or not row["cuda"] or row["versions"] != pins:
        raise ValueError("Unexpected GPU environment")
    encoded = json.dumps(profile, sort_keys=True).encode()
    profile["config_id"] = hashlib.sha256(encoded).hexdigest()[:16]
    return profile


def index_runs(records, profiles, manifest):
    indexed = {}
    for row in records:
        model = row["model"]
        dataset_id = row["dataset_id"]
        key = dataset_id, model, row["fold"]
        if model not in profiles or dataset_id not in manifest.index or row["fold"] not in range(3):
            raise ValueError(f"Unexpected run {key}")
        if key in indexed:
            raise ValueError(f"Duplicate run {key}")
        if any(row.get(k) != v for k, v in profiles[model].items()):
            raise ValueError(f"Configuration mismatch {key}")
        if row["checksum"] != manifest.at[dataset_id, "checksum"]:
            raise ValueError(f"Checksum mismatch {key}")
        if row["status"] == "success":
            if not valid_metrics(row) or row["error"] != "":
                raise ValueError(f"Invalid successful run {key}")
        elif row["status"] not in ("failed", "unsupported") or not row["error"]:
            raise ValueError(f"Invalid status {key}")
        elif any(row.get(metric) is not None for metric in ("score", "fit_s", "predict_s")):
            raise ValueError(f"Unexpected measurements on unsuccessful run {key}")
        indexed[key] = row
    return indexed


def summarize(runs):
    outcomes = []
    for (dataset_id, model), group in runs.groupby(["dataset_id", "model"]):
        successful = group.status.eq("success")
        complete = successful.sum() == 3
        status = "success"
        if not complete:
            status = next(s for s in ["missing", "failed", "unsupported"] if s in group.status.values)
        outcomes.append(dict(
            dataset_id=dataset_id, model=model, config_id=group.config_id.iloc[0],
            device=group.device.iloc[0], hardware=group.hardware.iloc[0],
            completed_folds=int(successful.sum()), status=status, available=complete,
            eligible=None if status == "missing" else not group.status.eq("unsupported").any(),
            mean_balanced_accuracy=group.score.mean() if complete else None,
            median_total_s=(group.fit_s + group.predict_s).median() if complete else None,
        ))
    return pd.DataFrame(outcomes)


def boost_profiles(rows):
    if {r["model"] for r in rows} != set(GPU_PARAMS):
        raise ValueError("Expected all three GPU boosting configurations")
    if any(r["status"] != "success" or r.get("gpu_verified") is not True for r in rows):
        raise ValueError("Unverified GPU training")
    cuda = rows[0]["cuda"]
    if not cuda:
        raise ValueError("Missing CUDA version")
    return {model: boost_profile(model, "Tesla T4", cuda) for model in GPU_PARAMS}


def build(gpu_path, boost_path=None):
    ids = cohort_ids()
    manifest = pd.read_csv(ROOT / "configs/datasets.csv").set_index("dataset_id").loc[ids]
    if not manifest.index.is_unique or not manifest.checksum.is_unique:
        raise ValueError("Duplicate dataset IDs or identical prepared files")
    if not manifest.group_id.is_unique or manifest.group_id.isna().any():
        raise ValueError("Expected one dataset per independent group")
    profiles = {model: configuration(model) for model in PARAMS}
    cpu = []
    for path in RUNS.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf8"))
        model = row["model"]
        if model in profiles and row["dataset_id"] in ids:
            if row["config_id"] == profiles[model]["config_id"]:
                cpu.append(row)
    gpu = gpu_records(gpu_path) if gpu_path else []
    if gpu:
        if any(row["model"] != "tabpfn" for row in gpu):
            raise ValueError("Expected only TabPFN records in GPU export")
        profiles["tabpfn"] = gpu_profile(gpu[0])
    models = MODELS
    if boost_path:
        boost = gpu_records(boost_path, boost=True)
        profiles.update(boost_profiles(boost))
        gpu.extend(boost)
        models = [*MODELS, *GPU_PARAMS]
    indexed = index_runs(cpu + gpu, profiles, manifest)
    datasets, attempts, audit = [], [], []
    pilot_groups = set(manifest.loc[list(PILOT_IDS), "group_id"])
    for dataset_id in ids:
        record = dict(manifest.loc[dataset_id], dataset_id=dataset_id)
        features, target, folds = load_dataset(record)
        # Keep split diagnostics separate from recommendation inputs.
        labeled = pd.concat([features, target], axis=1)
        patterns = pd.util.hash_pandas_object(labeled, index=False)
        overlap = (folds.groupby(patterns).nunique() > 1).sum()
        audit.append(dict(dataset_id=dataset_id, name=record["name"],
                          split_sha256=checksum(ROOT / f"data/splits/{dataset_id}.csv"),
                          shared_labeled_patterns=int(overlap)))
        datasets.append(dict(dataset_id=dataset_id, group_id=record["group_id"],
                             is_pilot=record["group_id"] in pilot_groups,
                             **meta_features(features, target)))
        for model in models:
            profile = profiles.get(model, dict(device="cuda", hardware=None, config_id=None))
            for fold in range(3):
                key = dataset_id, model, fold
                count = int((folds == fold).sum())
                row = indexed.get(key)
                if row and row["n_validation"] != count:
                    raise ValueError(f"Wrong validation workload {key}")
                if row is None:
                    row = dict(dataset_id=dataset_id, model=model, fold=fold, **profile,
                               checksum=record["checksum"], n_validation=count,
                               status="missing", error="No matching shard")
                metrics = {k: row[k] if row["status"] == "success" else None
                           for k in ["score", "fit_s", "predict_s"]}
                fields = ["dataset_id", "model", "fold", "checksum", "n_validation",
                          "config_id", "device", "hardware", "status", "error"]
                attempts.append({**{k: row[k] for k in fields}, **metrics})

    runs = pd.DataFrame(attempts)
    features = pd.DataFrame(datasets)
    summary = summarize(runs)
    selector = features.merge(summary, on="dataset_id", validate="one_to_many")
    if len(selector) != len(ids) * len(models) or selector.duplicated(["dataset_id", "model"]).any():
        raise ValueError("Invalid dataset-candidate join")
    if boost_path and not summary.available.all():
        raise ValueError("Cannot publish an incomplete nine-candidate grid")
    incomplete = runs.status.eq("missing").any()
    output = RUNS / "partial" if incomplete else RESULTS
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("runs", runs), ("meta_features", features),
                        ("split_audit", pd.DataFrame(audit)),
                        ("model_summary", summary), ("selector_dataset", selector)]:
        table.to_parquet(output / f"{name}.parquet", index=False)
    print("Tables saved to", output)
    print(pd.crosstab(runs.model, runs.status))
    print("Available candidates:", summary.available.sum(), "of", len(summary))
    return int(incomplete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, default=RESULTS / "runs/tabprism_gpu.zip")
    parser.add_argument("--partial", action="store_true", help="Audit CPU coverage before GPU export")
    parser.add_argument("--boost", type=Path, help="Validated Phase 8 GPU boosting export")
    args = parser.parse_args()
    if args.partial and args.boost:
        parser.error("--boost requires the complete original grid")
    raise SystemExit(build(None if args.partial else args.gpu, args.boost))
