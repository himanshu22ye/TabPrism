"""Recommend classifiers from a labeled CSV without fitting candidate models."""

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation import ROOT, validate_dataset
from selector import recommend

MAX_BYTES = 10 * 1024 * 1024
SELECTOR = json.loads((ROOT / "results/selector.json").read_text(encoding="utf8"))


def recommend_csv(stream, target, budget, gpu=False):
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Budget must be positive and finite")
    raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("CSV exceeds 10 MiB")
    if not raw or b"\x00" in raw:
        raise ValueError("Expected a nonempty UTF-8 CSV")
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text), strict=True)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header):
            raise ValueError("CSV requires named columns")
        if len(set(header)) != len(header):
            raise ValueError("Duplicate column names")
        if target not in header or not target.strip():
            raise ValueError("Target column not found")
        if any(len(row) != len(header) for row in reader if row):
            raise ValueError("Inconsistent CSV row width")
        data = pd.read_csv(io.StringIO(text), dtype={target: "string"})
    except (UnicodeError, csv.Error, pd.errors.ParserError) as error:
        raise ValueError("Invalid UTF-8 CSV") from error

    labels = data.pop(target).str.strip().replace("", pd.NA)
    reason = validate_dataset(data, labels)
    if reason:
        raise ValueError(reason)
    if data.isna().all().any():
        raise ValueError("Remove columns containing only missing values")
    if data.isin([np.inf, -np.inf]).any().any():
        raise ValueError("Features must not contain infinity")

    result = recommend(SELECTOR, data, labels, budget, gpu)
    for rank, choice in enumerate(result["choices"], start=1):
        choice["rank"] = rank
        choice["estimated_balanced_accuracy"] = choice.pop("score")
        choice["estimated_fold_s"] = choice.pop("time_s")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--budget", type=float, required=True, help="Seconds per fold")
    parser.add_argument("--gpu", action="store_true", help="Allow the T4 candidate")
    args = parser.parse_args()
    try:
        with args.csv.open("rb") as file:
            result = recommend_csv(file, args.target, args.budget, args.gpu)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
