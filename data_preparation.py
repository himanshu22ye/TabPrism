"""Prepare frozen OpenML classification inputs and shared validation folds."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PILOT_IDS = (31, 1464, 334, 50, 23)


def main_sources():
    sources = pd.read_csv(ROOT / "configs/main_sources.csv", keep_default_na=False)
    return sources.set_index("dataset_id")


def cohort_ids():
    ids = [*PILOT_IDS, *main_sources().index]
    if len(ids) != 40 or len(set(ids)) != 40:
        raise ValueError("Expected 40 distinct frozen datasets")
    return ids


def frozen_source(dataset_id):
    source = main_sources().loc[dataset_id]
    path = ROOT / "data/openml" / f"{dataset_id}.pq"
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(source.url, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != source.sha256:
            raise ValueError("OpenML download differs from the frozen source")
        path.write_bytes(payload)
    if checksum(path) != source.sha256:
        raise ValueError("OpenML cache differs from the frozen source")
    features = pd.read_parquet(path)
    target = features.pop(source.target).cat.remove_unused_categories()
    if source["drop"]:
        features = features.drop(columns=source["drop"].split("|"))
    return SimpleNamespace(data=features, target=target, details=source.to_dict())


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_dataset(features, target):
    """Return the first problem found, or an empty string for a valid dataset."""
    if not isinstance(target, pd.Series):
        return "Expected a single target column"
    if target.isna().any():
        return "Target contains missing labels"
    if features.shape[1] == 0:
        return "No feature columns found"
    if not features.columns.is_unique:
        return "Duplicate feature names"
    if target.name in features:
        return "Target column also appears in the features"
    if "row_id" in features:
        return "row_id is reserved for tracking rows"
    if target.name in (None, "row_id"):
        return "Invalid target column name"

    numeric = pd.api.types.is_numeric_dtype(target)
    boolean = pd.api.types.is_bool_dtype(target)
    if numeric and not boolean:
        return "Numeric target requires classification review"

    class_counts = target.value_counts()
    class_counts = class_counts[class_counts > 0]
    if len(class_counts) < 2:
        return "Need at least two classes"
    if class_counts.min() < 3:
        return "Each class needs at least three rows"
    return ""


def make_folds(target):
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    row_ids = np.arange(len(target))
    folds = np.full(len(target), -1)
    for fold_number, (_, validation_rows) in enumerate(splitter.split(row_ids, target)):
        folds[validation_rows] = fold_number
    return pd.DataFrame({"row_id": row_ids, "validation_fold": folds})


def verify_folds(target, fold_data):
    if not np.array_equal(fold_data["row_id"], np.arange(len(target))):
        raise ValueError("Row IDs do not match the prepared data")
    fold_numbers = fold_data["validation_fold"]
    if set(fold_numbers) != {0, 1, 2}:
        raise ValueError("Expected exactly three validation folds")
    counts = pd.crosstab(target.reset_index(drop=True), fold_numbers)
    smallest = counts.min(axis=1)
    if (smallest == 0).any():
        raise ValueError("A validation fold is missing a class")
    largest = counts.max(axis=1)
    if (largest - smallest > 1).any():
        raise ValueError("Invalid per-class fold distribution")


def download_dataset(dataset_id):
    from sklearn.datasets import fetch_openml

    options = dict(data_id=dataset_id, as_frame=True, cache=False, n_retries=1)
    try:
        return fetch_openml(**options)
    except TypeError as error:
        # The pandas ARFF parser can treat numeric category names as integers.
        if "expected string or bytes-like object" not in str(error):
            raise
        return fetch_openml(**options, parser="liac-arff")


def prepare_dataset(dataset_id, existing_record, reviewed=False, cohort=False):
    dataset_file = ROOT / "data" / "prepared" / f"{dataset_id}.parquet"
    fold_file = ROOT / "data" / "splits" / f"{dataset_id}.csv"
    already_saved = existing_record.get("status") == "eligible"
    if already_saved and dataset_file.exists():
        if checksum(dataset_file) != existing_record["checksum"]:
            raise ValueError("Prepared data checksum mismatch")
        dataset = pd.read_parquet(dataset_file)
        if not np.array_equal(dataset["row_id"], np.arange(len(dataset))):
            raise ValueError("Prepared row IDs changed")
        target = dataset[existing_record["target"]]
        if not fold_file.exists():
            fold_file.parent.mkdir(parents=True, exist_ok=True)
            make_folds(target).to_csv(fold_file, index=False)
        saved_folds = pd.read_csv(fold_file)
        verify_folds(target, saved_folds)
        if not saved_folds.equals(make_folds(target)):
            raise ValueError("Saved folds differ from seed-42 splits")
        return existing_record

    if cohort and dataset_id not in PILOT_IDS:
        source = frozen_source(dataset_id)
    else:
        source = download_dataset(dataset_id)
    features = source.data
    target = source.target
    details = source.details
    dataset_info = dict(
        dataset_id=dataset_id,
        name=details["name"],
        version=details["version"],
        target=details.get("default_target_attribute", ""),
        group_id=details["name"].casefold(),
        tabpfn_overlap="possible",
        rows=len(features),
        features=features.shape[1],
        missing=int(features.isna().sum().sum()),
    )
    reason = validate_dataset(features, target)
    if dataset_id not in PILOT_IDS and not reviewed and not already_saved:
        reason = reason or "Review grouped/time-based split requirements before inclusion"
    if reason and already_saved:
        raise ValueError(reason)
    if reason:
        return dict(dataset_info, status="excluded", reason=reason)

    if not features.index.equals(target.index):
        raise ValueError("Feature and target rows differ")
    features = features.reset_index(drop=True)
    target = target.reset_index(drop=True)
    dataset = features.copy()
    dataset[target.name] = target
    if dataset_id == 334:
        # MONK's repeated training cases also appear in the full truth table.
        dataset = dataset.drop_duplicates(keep="first", ignore_index=True)
        if len(dataset) != 432 or dataset[features.columns].duplicated().any():
            raise ValueError("Expected 432 distinct MONK's feature combinations")
        target = dataset[target.name]
        dataset_info["rows"] = len(dataset)
        dataset_info["missing"] = int(dataset[features.columns].isna().sum().sum())
        dataset_info["subset_rule"] = "first occurrence of each feature-label pair"

    fold_data = make_folds(target)
    verify_folds(target, fold_data)
    dataset.insert(0, "row_id", fold_data["row_id"])
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    fold_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = dataset_file.with_suffix(".tmp")
    dataset.to_parquet(temp_file, index=False)
    pd.testing.assert_frame_equal(
        dataset, pd.read_parquet(temp_file), check_dtype=False, check_categorical=False
    )
    if already_saved and checksum(temp_file) != existing_record["checksum"]:
        raise ValueError("Downloaded data differs from frozen manifest")
    temp_file.replace(dataset_file)
    fold_data.to_csv(fold_file, index=False)
    verify_folds(target, pd.read_csv(fold_file))
    fold_sizes = fold_data.validation_fold.value_counts().sort_index()
    return dict(
        dataset_info, target=target.name, status="eligible", reason="", checksum=checksum(dataset_file),
        class_counts=json.dumps(target.value_counts().to_dict(), default=int),
        fold_sizes=json.dumps(fold_sizes.tolist()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=int, default=[31])
    parser.add_argument("--cohort", action="store_true", help="Prepare all frozen datasets")
    parser.add_argument(
        "--reviewed", action="store_true",
        help="Confirm additional IDs are independent-row classification tasks",
    )
    arguments = parser.parse_args()
    if arguments.cohort:
        arguments.ids = cohort_ids()
        arguments.reviewed = True
    if min(arguments.ids) < 1:
        parser.error("OpenML IDs must be positive")
    manifest = ROOT / "configs" / "datasets.csv"
    records = {}
    if manifest.exists():
        rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        for row in rows.to_dict("records"):
            records[int(row["dataset_id"])] = row

    failed = False
    for dataset_id in dict.fromkeys(arguments.ids):
        existing_record = records.get(dataset_id, {})
        try:
            record = prepare_dataset(dataset_id, existing_record, arguments.reviewed,
                                     arguments.cohort)
        except OSError as error:
            if existing_record.get("status") == "eligible":
                print(f"{dataset_id}: failed: {error}")
                failed = True
                continue
            record = dict(dataset_id=dataset_id, status="failed", reason=str(error))
        except (ImportError, TypeError, ValueError, AssertionError, RuntimeError) as error:
            print(f"{dataset_id}: failed: {error}")
            failed = True
            continue
        if record != existing_record:
            records[dataset_id] = record
            manifest.parent.mkdir(exist_ok=True)
            temp_file = manifest.with_suffix(".tmp")
            pd.DataFrame(list(records.values())).to_csv(temp_file, index=False)
            temp_file.replace(manifest)
        detail = record.get("reason") or record.get("fold_sizes")
        print(dataset_id, record["status"], detail)
        if record["status"] != "eligible":
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
