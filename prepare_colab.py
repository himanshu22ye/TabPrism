"""Bundle only the verified pilot files for transfer to Colab."""

import argparse
import json
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from benchmark import PILOT_IDS, ROOT, checksum, cohort_ids, load_dataset, preprocessing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="store_true")
    parser.add_argument("--boost", action="store_true", help="Include Phase 8 CUDA runner and full cohort")
    args = parser.parse_args()
    if args.boost:
        args.cohort = True
    files = ["benchmark.py", "data_preparation.py", "requirements-gpu.txt",
             "configs/datasets.csv"]
    manifest = pd.read_csv(ROOT / files[-1]).set_index("dataset_id")
    if args.cohort:
        files.append("configs/main_sources.csv")
    if args.boost:
        files.extend(["gpu_boost.py", "requirements-boost.txt"])
    for dataset_id in (cohort_ids() if args.cohort else PILOT_IDS):
        features, target, folds = load_dataset(dict(manifest.loc[dataset_id], dataset_id=dataset_id))
        for fold in range(3):
            train = features.loc[folds != fold]
            values = preprocessing(train, "tabpfn").fit_transform(train)
            print(dataset_id, fold, values.shape, target.nunique())
        files.extend([f"data/prepared/{dataset_id}.parquet", f"data/splits/{dataset_id}.csv"])

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    hashes = {name: checksum(ROOT / name) for name in files}
    metadata = json.dumps(dict(base_commit=commit, hashes=hashes), sort_keys=True)
    path = ROOT / "data" / ("tabprism_main.zip" if args.cohort else "tabprism_pilot.zip")
    if args.boost:
        path = ROOT / "data/tabprism_boost.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
        archive.writestr("pilot.json", metadata)
    print(path, checksum(path))


if __name__ == "__main__":
    main()
