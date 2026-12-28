# Compute-Aware TabPFN Model Selector

The goal is to recommend up to three classifiers for a labeled tabular dataset
using historical benchmark results, a time budget and available hardware.

## Local setup

Run these commands in PowerShell from the project root. The existing Conda
environment lives in `tabenv` and uses Python 3.13.12. If starting from a fresh
checkout, create it first with `conda create --prefix .\tabenv python=3.13 pip`.

```powershell
.\tabenv\python.exe -m pip install -r requirements.txt
.\tabenv\python.exe -m pip check
.\tabenv\python.exe -c "import numpy, pandas, sklearn, pyarrow; print('Imports OK')"
```

The four pinned packages passed the import check on Python 3.13.12.
To check Parquet support separately, run `.\tabenv\python.exe -c "import pyarrow.parquet"`.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap and verification criteria.

## Phase 1 - Prepare the pilot

Run the first ID, then the full pilot twice from the project root.

```powershell
.\tabenv\python.exe data_preparation.py
.\tabenv\python.exe data_preparation.py 31 1464 334 50 23
.\tabenv\python.exe data_preparation.py 31 1464 334 50 23
.\tabenv\python.exe -m unittest discover -s tests -v
```

The default ID is 31. Check `configs/datasets.csv` for each outcome. A failed
download can be retried with the same command. An exclusion needs review.
The command exits nonzero if any requested ID fails or is excluded.

- Use independent-row classification tasks with a single nominal label,
  no missing labels and at least three examples per class. Numeric targets
  require review. Reject grouped and time-dependent tasks. The five pilot IDs
  are preselected. For replacements, inspect the source and use `--reviewed`
  only after confirming independent rows. Choose by eligibility before scoring.
- Group IDs start with the lowercased source name. Review related datasets
  together before evaluation. TabPFN overlap is flagged as possible until checked.
- `data/prepared/<id>.parquet` stores source-order rows with zero-based
  `row_id`. Remove that ID and the manifest target column from model inputs.
  Retain missing features. Fit preprocessing only inside each training fold.
- `data/splits/<id>.csv` assigns each row to one of three shuffled stratified
  validation folds (seed 42). Train on the other two. Reruns verify file SHA-256,
  row IDs, class balance and exact agreement with regenerated assignments.

### Pilot benchmark protocol

Use the same prepared rows and folds for every candidate. For ID 334, keep
only the first occurrence of each feature-label pair (432 distinct cases). Report mean balanced
accuracy and median fit plus prediction seconds over three successful folds.
Time preprocessing with fitting and validation transforms with prediction.
Record hardware and failures. Use one CPU job and one thread per model.
Start with Logistic Regression (max_iter=1000), Random Forest (100 trees),
CatBoost (100 iterations), LightGBM and XGBoost (100 estimators each), seed
42 where supported. Keep remaining defaults fixed by version. Use TabPFN
only on a compatible Colab GPU with a pinned checkpoint. Mark candidates
unsupported if their documented row, feature or class limits are exceeded.
Verify exact limits with the chosen checkpoint before GPU runs. Freeze the
main cohort after measuring pilot throughput.


### Phase 4 main benchmark

The frozen cohort contains the five design datasets and 35 OpenML sources in
`configs/main_sources.csv`. The source list records the original Parquet URLs,
SHA-256 hashes, OpenML license labels and excluded identifier columns.
The order of the 35 reviewed IDs was shuffled with seed 42 before scoring.

1. In the project environment, run `python data_preparation.py --cohort`.
   Verify all 40 entries before benchmarking. Cached inputs must match the manifest.
2. Run `python benchmark.py --cohort` for CPU measurements. To resume a subset,
   use e.g. `python benchmark.py --cohort --dataset 29 38`. Add
   `--retry-failed` after fixing a recorded failure. Without `--cohort`, the
   benchmark still defaults to the pilot.
3. Run `python prepare_colab.py --cohort`. Put `data/tabprism_main.zip` in
   My Drive and open `notebooks/tabpfn_colab.ipynb` on a T4. Verify the notebook
   archive hash and base commit against your own bundle before running.
   A freshly built ZIP can have a different digest due to timestamps. The notebook
   checks file hashes, runs a smoke test, processes batches of ten and verifies
   restart behavior. It saves the shards to Drive and exports `tabprism_gpu.zip`.
4. Keep that export under `results/runs/` and run `python meta_features.py`.
   Use `--gpu PATH` for an alternate archive. Rebuilding uses the original
   runner, inputs and dependency versions. The raw JSON files and ZIP remain local.
   `--partial` writes an incomplete CPU audit without the GPU archive and exits
   nonzero for missing runs. Rerun with the archive for the final tables.

The output directory contains `runs.parquet` (one row per expected attempt),
`meta_features.parquet` (one labeled dataset profile), `model_summary.parquet`
and `selector_dataset.parquet` (one row per dataset and candidate). Only three
successful folds produce a score and runtime. Missing, failed and unsupported
outcomes remain visible. `is_pilot` identifies design groups excluded from
headline evaluation. IDs, group labels, pilot flags and measured outcomes are
metadata or targets, not predictive features.

`split_audit.parquet` records split hashes and counts distinct labeled patterns
appearing in multiple folds. Equal observations do not establish identical
subjects. This benchmark estimates row-level generalization and may be optimistic
on repeated patterns. The audit counts are excluded from model inputs.
