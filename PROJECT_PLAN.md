# PROJECT_PLAN.md — Compute-Aware TabPFN Model Selector

## 1. Objective

Build a meta-learning system that recommends suitable ML algorithms for a new labeled tabular classification dataset under a specified time budget and available hardware.

Rather than manually trying every algorithm on every new dataset, benchmark candidate models on a collection of historical datasets, learn the relationship between dataset characteristics and model performance, and use that knowledge to recommend candidates for unseen datasets.

TabPFN is one pretrained candidate, not a model that this project trains from scratch. The model selector is a separate meta-learning system.

**Input:** Labeled CSV, target column, time budget (seconds), GPU availability.
**Output:** Up to three eligible candidates, estimated balanced accuracy, estimated benchmark-fold runtime, hardware profile, and a short reason for the recommendation. If no model is estimated to meet the constraints, return a reason rather than forcing a recommendation.

## 2. Scope and success criteria

- Target timeline: 10–15 days; prioritize a reproducible experimental MVP.
- Start with 5 pilot datasets, expand to 30–40 datasets if measured compute permits. 80 datasets is an expansion target, not a promised result.
- Support binary and multiclass tabular classification; exclude regression, time-series and tasks requiring grouped row-level validation from the first release.
- Candidate models: Logistic Regression, Random Forest, CatBoost, LightGBM, XGBoost, and TabPFN.
- Primary metric: balanced accuracy; optional binary ROC-AUC as a secondary metric.
- Fixed seed: 42. Use 3 shared stratified folds per dataset. Pin configurations and package versions before the main benchmark.
- Evaluate the selector on unseen dataset groups and compare it with a fixed best-model baseline without leakage.
- Finish with measured results, reproducible code, README and a working recommendation demo. A CLI demo is sufficient for the 10-day MVP; add the FastAPI demo and charts by day 15 if feasible.

| Datasets | Models | Folds | Planned attempts |
|---:|---:|---:|---:|
| 5 | 6 | 3 | 90 |
| 30 | 6 | 3 | 540 |
| 40 | 6 | 3 | 720 |
| 80 | 6 | 3 | 1,440 |

These are planned attempts, not completed results. Forty datasets supply only forty independent dataset profiles (fewer independent groups if near-duplicates exist); folds and candidate rows do not multiply the independent evidence for the selector.

## 3. Architecture and data flow

```mermaid
flowchart TD
    A[OpenML datasets] --> B[Curate dataset manifest and save shared folds]
    B --> C[CPU model benchmarks]
    B --> D[TabPFN Colab GPU benchmarks]
    B --> E[Extract dataset meta-features]
    C --> F[Merge benchmark records]
    D --> F
    F --> G[Aggregate dataset-model outcomes]
    E --> H[Build selector meta-dataset]
    G --> H
    H --> I[Fit nearest-neighbor selector and baselines]
    I --> J[Grouped held-out evaluation]
    I --> K[Save final selector artifacts]
    L[New labeled CSV and compute budget] --> M[Extract same meta-features]
    M --> N[Estimate score and runtime, filter and rank]
    K --> N
    N --> O[CLI or FastAPI recommendations]
```

There are two distinct kinds of evaluation: row-level folds measure candidate performance; dataset-group-level holdouts measure generalization of the selector. Do not mix the two.

## 4. Tools and execution environment

| Work | Environment | Tools |
|---|---|---|
| Coding, orchestration and Git | Laptop / VS Code + Codex | Python, Conda, Git |
| Dataset collection, folds and profiling | Laptop | OpenML via scikit-learn, pandas, NumPy |
| Classical model training | Laptop CPU | scikit-learn, CatBoost, LightGBM, XGBoost |
| TabPFN benchmark | Colab GPU | PyTorch, compatible pinned TabPFN checkpoint |
| Merge, selector training and evaluation | Laptop | pandas, PyArrow/Parquet, scikit-learn, Matplotlib |
| Demo | Laptop | CLI, then FastAPI/Uvicorn |
| GPU result persistence | Drive or other durable storage | Per-fold result shards and manifests |

Use the existing Conda environment if suitable; Python 3.11 is the proposed compatibility starting point if a new environment is needed. Verify imports and pin actual working versions, including a separate GPU dependency record. Do not install globally. Use one CPU job at a time with limited model threads, then adjust only after observing CPU/RAM usage. Use Colab only after the local runner and pilot split files work. Check TabPFN checkpoint access, license, input limits and compatibility before GPU runs. Never store access tokens in code or Git.

## 5. Repository structure

Start with an empty project directory containing only the planning files. The tree below is the intended structure after implementation; create each file only when its phase requires it.

```text
meta_tabfn/
├── AGENTS.md
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt
├── .gitignore
├── data_preparation.py
├── benchmark.py
├── meta_features.py
├── selector.py
├── evaluate.py
├── api.py
├── configs/
│   └── datasets.csv
├── notebooks/
│   ├── tabpfn_colab.ipynb
│   └── results.ipynb
├── data/
│   └── splits/
├── results/
│   └── runs/
└── tests/
```

Keep reusable logic in Python scripts. Notebooks are for Colab launch and exploration, not duplicate implementations. Keep dataset caches, bulk results, credentials, temporary files and environment folders out of Git. Commit small manifests, dependency records, selected result tables/figures and code. Do not reorganize working files purely to match this example.

## 6. Implementation roadmap

All phases and tasks below are planned, starting from a blank project. No implementation, dataset download, benchmark or experiment is assumed to have been completed. Mark tasks complete only after verifying them.

### Phase 0 — Project setup (start of Day 1, laptop)

- [x] Create a project folder, open it in VS Code and attach it as the primary local Codex project.
- [x] Place AGENTS.md and this plan in the project root; initialize Git and create a .gitignore for datasets, virtual environments, secrets, caches and bulky artifacts.
- [x] Activate an existing compatible Conda environment or create a dedicated one. Start with Python 3.11 if creating a new environment; verify compatibility with chosen packages.
- [x] Install only foundational dependencies needed now. Add CPU and GPU packages in their respective benchmark phases, not all at once.
- [x] Create a minimal README with the objective and setup commands. Record the exact working dependency versions.

Example initial commands (PowerShell, adjust environment name if necessary):

```powershell
conda create -n tfm-selector python=3.11 -y
conda activate tfm-selector
python -m pip install pandas numpy scikit-learn pyarrow
python -c "import pandas, numpy, sklearn, pyarrow; print('Imports OK')"
git init
```

Skip environment creation if reusing a compatible environment. Do not run package installation globally.

Deliverables: initialized project folder, working local environment, .gitignore, README.md and initial dependency record.
Acceptance: Python imports succeed in the intended environment; Git status shows the correct project, with no secrets or datasets tracked.

### Phase 1 — Data preparation and benchmark design (Days 1–2, laptop)

- [x] Implement data_preparation.py from scratch. Accept OpenML dataset IDs as command-line arguments and default to dataset ID 31. Fetch each dataset, separate features and labels, attach stable row IDs, and cache the prepared inputs with a manifest.
- [x] Implement StratifiedKFold(n_splits=3, shuffle=True, random_state=42); write a row_id and validation_fold CSV for every accepted dataset. Do not fit model-specific feature transformations here.
- [x] Smoke-test with OpenML ID 31, then try pilot IDs 31, 1464, 334, 50 and 23. All five loaded and passed the implemented label and feature checks. No exclusions or replacements.
- [x] Confirm each dataset can be loaded and its saved row IDs reproduce the same folds on a second run. Example commands after implementation: python data_preparation.py 31 and python data_preparation.py 31 1464 334 50 23.
- [x] Inspect shapes, labels, missingness, class counts and fold sizes; reject tasks without sufficient examples per class.
- [x] Review source documentation and repeated patterns for all five pilots. See the data review below.
- [x] Resolve ID 334 with the approved distinct-case subset and verify regenerated folds.
- [x] Record dataset ID/version, target, dimensions, group ID, eligibility/exclusion reason, checksum, and known/possible TabPFN benchmark overlap.
- [x] Save stable row order, frozen subset if necessary, and shared fold CSV with row_id and validation_fold (0, 1, 2). For fold k, train on the other two folds.
- [x] Document primary metric, timed workload, fixed configurations and candidate size/device rules.
- [x] Determine final cohort size from pilot throughput; freeze before main runs.

Deliverables: data_preparation.py, configs/datasets.csv, data/splits/ and prepared dataset cache.
Acceptance: all 5 pilot datasets have matching row IDs, reproducible disjoint folds covering every row once, and valid target distributions; exclusions are documented.

#### Phase 1 data review

- Keep [31](https://archive.ics.uci.edu/dataset/144/) and [50](https://archive.ics.uci.edu/dataset/101/) for row-level prediction. All 1,000 credit profiles and 958 board states are distinct. This does not test unseen board symmetries.
- Keep [1464](https://archive.ics.uci.edu/dataset/176/) and [23](https://archive.ics.uci.edu/dataset/30/). UCI describes sampled donors and survey respondents. Equal profiles can represent different people. No individual identifiers are available to prove independence. Do not collapse observations on feature equality alone.
- [334](https://archive.ics.uci.edu/dataset/70/) uses the first occurrence of each exact feature-label pair in source order. Removed 169 repeats from 601 rows. Reset row IDs and regenerated seed-42 folds for 432 distinct inputs. Original files are archived locally in data/original_334/.

### Phase 2 — CPU benchmark runner (Days 3–4, laptop)

- [x] Install CPU dependencies in the project environment (python -m pip install catboost lightgbm xgboost). Verify imports and pin the compatible working versions before the main grid.
- [x] Build benchmark.py for Logistic Regression on one fold of dataset 31, then all three folds; repeat for Random Forest.
- [x] Add CatBoost, LightGBM and XGBoost with simple documented family-specific preprocessing and fixed model parameters.
- [x] Fit imputation, encoding and scaling only on each training fold. Include preprocessing in timing. Record actual device and thread limit. Use a consistent machine and timing method. For Logistic Regression impute, encode categories and scale numerics; Random Forest does not need scaling. Use documented native categorical handling or training-fitted encoding for boosting models.
- [x] Save one result per dataset–model–fold with an atomic write. Resume from completed valid keys using dataset checksum and configuration ID; preserve explicit failures or unsupported runs.
- [x] Run the 75 planned CPU pilot attempts and measure throughput.

Deliverables: benchmark.py, result shards, CPU pilot report.
Acceptance: 75 pilot keys accounted for, including failures; scores/times valid when successful; restart does not duplicate completed runs; one fold can be reproduced.

### Phase 3 — TabPFN GPU pilot (Days 5–6, Colab)

- [x] Run the shared benchmark runner in a thin Colab notebook. Verify nvidia-smi, CUDA availability, the base commit and the exact bundled runner hash.
- [x] Verified the executed Phase 3 runner against commit 2d87a33. Git checkout filters reproduce the archived benchmark.py byte-for-byte, including Windows line endings.
- [x] Pin the compatible checkpoint and dependencies; check licenses and supported input sizes.
- [x] Transfer the exact prepared inputs, manifest and fold files; compare checksums. Run one fold, then 15 planned TabPFN pilot attempts.
- [x] Synchronize GPU timing; record GPU model and relevant configuration. Persist result shards to durable storage and verify resumability.
- [x] Use pilot throughput to set the cohort size, eligibility rules and budget scenarios independently of model scores. Freeze the exact IDs in Phase 4.

Deliverables: notebooks/tabpfn_colab.ipynb, GPU dependency record, GPU result shards.
Acceptance: same schema as CPU runs, matching splits/checksums, durable results and measured device-specific timing; record unsupported or failed runs.

#### Phase 3 evidence and decisions

- [Executed notebook](https://colab.research.google.com/drive/1skub1uKHhOQ6TuAxZIboW4_VtFE9ygBc). Base commit 74e17be23646b0af43a093b74ffff687eadcc48e plus uncommitted runner SHA-256 57edce086c3999babdd31a862e64497995e8fa86b8308112fcc544fb882b6f85. All 14 transferred files matched. Rebuild with `python prepare_colab.py`, upload `data/tabprism_pilot.zip` to My Drive and verify the notebook digest and base commit against the new snapshot. Archive timestamps can change the digest.
- [TabPFN v2 by Prior Labs](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) requires attribution. The runner checks the [published checkpoint digest](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier.ckpt). No weights redistributed. Pilot limits are 10,000 training rows, 500 encoded features and 10 classes. Observed maxima were 982, 61 and 3.
- Colab Tesla T4, CUDA 12.4, Torch 2.6.0, TabPFN 2.0.9, four estimators, seed 42. Dataset 31 fold 0 scored 0.653761 balanced accuracy on 334 rows, fit 0.261 s and predict 4.927 s. All 15 keys succeeded. A second process preserved all hashes and modification times. Drive flushed and unmounted. Results, input hashes and environment freeze are in `My Drive/TabPrism/2b4313a2fdbdc0aff484e27441023690e0074f9d256521dc60a5a59119a83476/bd7929561bca1742/`.
- Set cohort size to 40 including the five pilots. Select 35 additional independent eligible groups using Phase 1 criteria and seed 42 without model scores. Exclude pilot groups from headline evaluation. At pilot sizes, 35 additional datasets imply about 106 CPU and 105 T4 timed seconds (525 CPU folds at 4.97/s and 105 GPU folds at 1.005/s). Estimates exclude setup and I/O. Larger inputs may cost substantially more. Freeze actual IDs in Phase 4.
- Use 0.1 s, 1 s and 6 s per median fold (fit plus prediction) for CPU-only and CPU-plus-T4 scenarios. These approximate the CPU median across dataset-model profiles (0.113 s), average T4 fold (0.995 s) and a rounded allowance for the first T4 fold (5.188 s). These thresholds apply to the measured hardware.

### Phase 4 — Main benchmark and meta-dataset (Days 7–9, laptop + Colab)

- [x] Freeze the final cohort (30–40 datasets total including reusable pilot records where configurations match). Extend the Phase 1 collection script to prepare every eligible dataset and verify its fold file before benchmarking. Run five CPU models locally and TabPFN on Colab; track failures and resume in batches. Count reused pilot records only once and flag design/pilot groups for exclusion from Phase 5 headline evaluation.
- [x] Implement meta_features.py: row count, feature count, missing-value share, categorical share, cardinality summaries, class count and minority-class share. Provide one deterministic profiling function for reuse in training and serving. Serving integration remains untested until Phase 6.
- [x] Merge completed and failed runs, validate expected keys, and create aggregate model outcomes only when all three folds succeed. Do not silently discard incomplete candidates; report coverage.
- [x] Assemble a dataset–candidate table joining dataset profiles to candidate score, time and eligibility outcomes.
- [x] Check duplicates, missing keys, invalid scores, inconsistent hardware/configuration and split mismatches.

Deliverables: runs.parquet, meta_features.parquet, model_summary.parquet, selector_dataset.parquet.
Acceptance: meta-dataset reconstructs from raw run shards; all expected run keys accounted for; joins have no duplicated dataset–candidate pairs.

#### Phase 4 verification

- Frozen 40 datasets (58,454 rows) including the five design groups. See `configs/main_sources.csv` for the 35 additions, source checksums and excluded columns. Selection preceded scoring. All 120 fold assignments passed regeneration checks.
- `python data_preparation.py --cohort`, `python benchmark.py --cohort` and `python prepare_colab.py --cohort` verified. Reused 75 CPU pilot results, scored 525 new CPU attempts and skipped all 600 on restart. Excluded 60 obsolete records.
- [Main Colab notebook](https://colab.research.google.com/drive/12mAbn3BY-bcOaVaHEK2U9s5gat82P4uD) verified 85 transferred files. The runner hash changed, so all 120 TabPFN folds ran under one Tesla T4 configuration (4856ae7ee1c7679e). Restart preserved the results. Downloaded GPU ZIP SHA-256 b9d7376ab9960aa393cf93548a19a42245537e4450c39b6e6cac07a9fab00b2a matched Colab. Runtime terminated.
- Rebuilt all tables twice with identical values. Verified all 240 means and median runtimes against raw shards, 720 unique successful attempts, 40 profiles and 240 unique candidate pairs. 210 pairs are outside pilot groups. Ten tests passed.
- Split audit found repeated labeled patterns across folds in 20 datasets. These are row-level estimates, with possible optimism from repeated patterns. Group IDs identify source datasets and do not prove subject independence. Keep diagnostics separate from prediction inputs.

### Phase 5 — Meta-learning and held-out evaluation (Days 10–12, laptop)

- [x] Load the selector dataset and define the training inputs (dataset profile) and prediction targets (per-candidate mean balanced accuracy and median fold time). Fix the nearest-neighbor configuration and eligibility rules using only pilot outcomes before headline evaluation.
- [x] Implement a nearest-neighbor selector: scale meta-features using training groups only; use up to five comparable training datasets with complete candidate outcomes. Predict mean score and median runtime for each candidate. Leave unsupported candidates or candidates lacking evidence unranked.
- [x] Filter by input size, device availability and predicted time (including profiling/recommendation overhead), then rank eligible models by predicted balanced accuracy. Return reasons when no candidate fits.
- [x] Define CPU-only and GPU-available budget scenarios from the pilot. Use device-specific timing; do not imply runtime transfers to arbitrary hardware.
- [x] Verified leave-one-group-out evaluation for the frozen Phase 4 group IDs. All 35 nonpilot datasets were evaluated in 34 group holdouts. Training-only scaling and baseline choices reproduced the saved results. Pilot groups were excluded from headline evaluation.
- [x] Screened 780 pairs for shared feature rows (order-independent, numeric values rounded to six significant digits). No matches found. OpenML 15 and 1510 cite the Wisconsin collection, so both are held out together as a precaution. Subject independence cannot be proved from these files.
- [x] Compare against Single Best (fixed candidate chosen from training groups for each budget), Always TabPFN where GPU eligible, and the measured feasible oracle as an upper reference.
- [x] Report observed regret, budget violations, coverage, failures, abstentions and cases without a feasible oracle. Compare common feasible datasets as well as coverage. Never claim improvement unless supported.
- [x] Save the evaluated configuration and refit the deployable selector on eligible historical benchmark data after evaluation; keep held-out evaluation results separate from final artifacts.

Deliverables: selector.py, evaluate.py, selector artifacts, evaluation tables.
Acceptance: complete grouped evaluation without leakage; comparison against baseline under CPU/GPU scenarios; measured regret and coverage with dataset counts. Negative results are valid.

#### Phase 5 verification

- Run `python evaluate.py` in tabenv. Rules were fixed before headline evaluation. Standardize the nine profile fields once per training dataset. Use up to five closest complete neighbors per candidate by Euclidean distance. Estimate balanced accuracy by mean and time by median. Rank by score, then runtime and name. Apply the Phase 3 TabPFN limits with conservative full-input encoded width.
- Hold out one source group at a time. Five pilot groups remain training-only. Each of 35 other datasets appears once per scenario across 34 holdout groups. CPU means the Phase 4 laptop and GPU availability adds its Tesla T4 candidate. Use 0.1, 1 and 6 seconds per benchmark fold. All policies and the feasible oracle pay the same median of three measured profile and ranking times per query. Costs combine recorded fold time and measured overhead, excluding file I/O. Repeated timing can change boundary decisions.
- Single Best maximizes the sum of training scores delivered within budget using a pilot overhead reserve. Always TabPFN selects it whenever GPU and size permit. Regret is undefined for abstentions, failures or violations. Coverage counts feasible recommendations over all held-out datasets. Common columns restrict to all methods meeting budget. Paired columns compare each method with the selector on their shared feasible datasets.
- `results/evaluation.csv` contains 525 method outcomes. See `results/evaluation_summary.csv` for 15 comparisons and `results/evaluation_config.json` for settings. At 1 s CPU, selector and Single Best covered 29 and 33 of 35 respectively. On their 29 common datasets, mean regrets were 0.0386 and 0.0639. At 6 s CPU Single Best had lower common regret. At 1 s with GPU, Always TabPFN had lower common regret but covered fewer datasets than the selector. No universal improvement.
- After evaluation, refit on all 40 profiles and export `results/selector.json`. Load with json.loads and pass to selector.recommend. Do not use the final artifact to report held-out performance.

### Phase 6 — Demo, documentation and reproducibility (Days 13–15, laptop)

- [x] Provide a CLI recommendation on a new labeled CSV; if time permits implement POST /recommend using FastAPI with CSV, target column, time budget and GPU flag.
- [x] Validate invalid targets, missing labels, unsupported inputs and nonpositive budgets. Do not train candidate models inside the recommendation endpoint.
- [x] Return ranked candidates, estimated balanced accuracy, benchmark-fold time, device details and optional explanation; test no feasible candidate case.
- [x] Create score/time and regret/coverage visualizations with hardware labels and dataset counts in notebooks/results.ipynb.
- [x] Document setup, pinned versions, exact cohort, actual run counts, measured metrics, API/CLI usage, architecture, assumptions and limitations in README.md.
- [x] Reproduce one CPU model across three folds from a clean environment; run recommendation smoke tests. Use only measured results in resume claims.

Deliverables: CLI and optional api.py, README, plots, selected evaluation outputs.
Acceptance: one reproducible benchmark plus valid and invalid recommendation demo requests; documentation explains how to repeat the workflow.

## 7. Data contracts and leakage prevention

| Artifact | Grain | Key fields |
|---|---|---|
| Dataset manifest | One frozen dataset | dataset_id, version, target, group_id, checksum, eligibility, overlap flag |
| Fold file | One prepared row | row_id, validation_fold |
| Run records | One dataset/model/fold/config/device attempt (one final record per logical key) | dataset_id, checksum, model, fold, config_id, score, fit_s, predict_s, n_validation, hardware, status, error |
| Meta-features | One dataset | dataset_id, size, feature and class statistics |
| Model summary | One dataset-model-config-device | mean balanced_accuracy, median total fold time, completed_folds, status |
| Selector dataset | One dataset and candidate for its chosen fixed profile | features, score target, time target, candidate, availability |
| Evaluation record | One held-out dataset and budget scenario | recommendation, actual score/time, oracle, regret, compliance, outcome |

Use median(fit_s + predict_s) across the three folds as runtime target, including preprocessing; model performance is the mean balanced accuracy. Record hardware and prediction workload. Predictions describe roughly 2/3 training rows and 1/3 validation rows, not full-dataset training time. Do not report peak memory unless consistently measured. Do not use validation outcomes as input features or feed held-out groups into scaling, selector fitting, tuning or baseline choice. Profile the full labeled input dataset consistently for the meta-task; it is not a preprocessing transformation fitted for candidate predictions.

Definition: regret = measured feasible oracle balanced accuracy minus actual balanced accuracy of a feasible recommendation. Report regret on feasible cases along with coverage/violations, rather than assigning zero regret to failures. Device/profile restrictions and measured overhead must be handled consistently in feasibility rules.

### Phase 7.1 - Frontend foundation (post-MVP)

- [x] Set up React, TypeScript and Vite with a reproducible dependency lockfile.
- [x] Define the three-color palette, local Inter font, spacing and shared navigation styles.
- [x] Build and smoke-test the overview and workspace shells, active links and action destinations.
- [x] Verify mobile layout and keyboard navigation in a real browser.

### Phase 7.2 - Landing page

- [x] Add the product introduction, Titanic example, project statistics, workflow, workspace links and footer.
- [x] Compare six classifiers by balanced accuracy or runtime and show CPU budget coverage against Single Best.
- [x] Reproduce the example with the CLI, build the frontend and check the chart toggle and route destinations in jsdom.
- [x] Visually verify desktop and narrow-screen layouts in a browser.

### Phase 7.3 - Dataset upload and configuration

- [x] Select or drop one CSV and preview up to five data rows locally.
- [x] Check file size, encoding, header names and preview row widths.
- [x] Highlight the target and configure a preset or custom positive budget and hardware.
- [x] Remove a file or reset the workspace. Verify the build and simulated interactions.
- [x] Check desktop and mobile layout in a real browser.

### Phase 7.4 - Backend integration and dataset statistics

- [x] Submit the CSV, target, per-fold budget and hardware through the existing recommendation API.
- [x] Reuse the selector profile for all nine statistics, including when no model fits.
- [x] Display the overview, expandable characteristics, validation errors and connection failures. Clear previous results on configuration changes.
- [x] Verify the production build, Python suite and simulated workspace against live FastAPI.

### Phase 7.5 - Recommendation results and explanations

- [x] Show the highest-ranked classifier, estimated balanced accuracy, fold time and device.
- [x] Compare multiple picks in API order with a table and switchable accuracy and runtime bars.
- [x] Explain rankings, budget overhead and benchmark hardware with links to similar OpenML datasets.
- [x] Verify the production build and simulated workspace with live CPU and GPU-eligible requests, one pick and no fit.

### Phase 7.6 - Responsive layout, testing and final polish

- [x] Verify the landing page and workspace at 320, 390, 768, 920, 1280 and 1600 CSS pixels in Chromium.
- [x] Check sticky section links, keyboard focus, active button contrast and the full stats row at 1600 x 900.
- [x] Keep wide tables independently scrollable and bring the selected target into view.
- [x] Test Titanic on CPU and Digits with GPU eligibility through Vite and FastAPI, including chart switching and expandable details.
- [x] Check reset, invalid budget, no fit and API validation. Run the frontend build and Python tests.

### Phase 8 — GPU boosting

- [x] Reuse the frozen folds, preprocessing and model settings for separate XGBoost, CatBoost and LightGBM GPU candidates. Keep the original six candidates usable.
- [x] Verify all 45 pilot folds on a T4, then all 360 GPU folds including the pilot. Confirm a restart preserves completed records.
- [x] Validate the combined 1,080 records, rerun held-out evaluation and verify CPU-only and GPU recommendations.

### Phase 9 - Production deployment

- [x] 9.1 Verify minimal serving dependencies, configurable API URL, origin handling, startup feedback and health check. Preserve local Vite proxy support.
- [x] 9.2 Build and smoke test the non-root Docker container on a configurable port.
- [x] 9.3 Verify a successful GitHub Actions run with tests, frontend build and container checks.
- [x] 9.4 Deploy the free Render API and verify public health and recommendation endpoints.
- [x] 9.5 Deploy the Vercel frontend and verify direct workspace navigation and API connectivity.
- [x] 9.6 Verify desktop and mobile uploads, tiny-budget handling, fresh container startup and public links. Add overview and workspace screenshots.
- [ ] 9.6 Confirm invalid input handling on the live site and wake-up after inactivity. A fresh deployment is a separate startup check.

## 8. Scheduling and scope control

| Days | Milestone | Gate |
|---|---|---|
| Start of day 1 | Environment and repository | Verified imports and Git setup |
| 1–2 | Data and splits | Five validated pilot datasets |
| 3–4 | CPU pilot | Runner and resume behavior verified |
| 5–6 | GPU pilot | Matched splits and durable GPU records |
| 7–9 | Main grid and meta-dataset | Frozen cohort; expected keys accounted for |
| 10–12 | Selector evaluation | Held-out comparisons and honest metrics |
| 13–15 | Demo and documentation | Clean reproduction and smoke tests |

If only 10 days are available, scale the cohort based on pilot estimates and prioritize grouped evaluation and CLI. Do not trade methodological correctness for dataset count. If free GPU access fails, report partial classical benchmark results and pending TabPFN work, not a completed comparison.

Defer until the MVP is verified: 80 datasets, extra foundation models, advanced meta-features/landmarkers, hyperparameter tuning, learned regressors beyond nearest neighbors, SHAP, MLflow, Docker, PostgreSQL, Streamlit or another frontend. These are optional extensions, not planned MVP dependencies.

## 9. Working with Codex

- AGENTS.md contains standing coding preferences; this file contains project scope, tasks and acceptance criteria.
- Read the relevant files before a phase. Explain the approach and implement only the requested phase, not the entire roadmap.
- Keep the code simple. Do not introduce unnecessary classes, services, frameworks, or files. Confirm major changes and new substantial dependencies.
- Run the smallest meaningful validation first. Record actual commands and results below. Do not mark a task complete without evidence.
- After review, update only the relevant checklist items and progress entry. Leave remaining work unchecked. Do not commit/push unless requested.
- Start each new chat by pointing to AGENTS.md, this plan, and the current phase.

Suggested first implementation request:
"Read AGENTS.md and PROJECT_PLAN.md. Start with Phase 0 only. Inspect the project folder and propose the minimal environment and repository setup. Do not create Phase 1 code yet. After setup, report verification results and wait for approval to begin Phase 1."

## 10. End-to-end execution order

1. Set up the local environment and repository (Phase 0).
2. Prepare pilot datasets and split files (Phase 1).
3. Run the local CPU pilot (Phase 2).
4. Run the GPU pilot on Colab and persist the results (Phase 3).
5. Freeze the main cohort, prepare any remaining datasets and execute the CPU/GPU grid; merge all run records and build meta-features (Phase 4).
6. Fit and evaluate the selector on held-out dataset groups; save deployable artifacts only after evaluation (Phase 5).
7. Launch the local demo, create charts, verify reproducibility and finish documentation (Phase 6).

Use this sequence as the dependency order. Do not advance to a later phase before the previous acceptance gate has been met or a limitation has been explicitly documented and approved.

## 11. Progress log

| Date | Phase | Status / evidence | Next action |
|---|---|---|---|
| Initial | 0 | Not started; no work or results assumed. | Set up the repository and environment. |
| 2026-12-27 | 0 | Partial. Python 3.13.12 in tabenv. Added README, requirements and ignore rules. Temporary git check-ignore passed. Project git init denied. pip install failed on PyPI DNS and all four imports failed. | Initialize Git, install dependencies, verify imports and status, then pin versions. |
| 2026-12-27 | 0 | Git status, git ls-files and git check-ignore passed. Python 3.13.12 in tabenv passed four imports, pip check and offline pip install --dry-run -r requirements.txt. Direct versions pinned. | Confirm VS Code workspace. Windows Application Control blocked pyarrow.parquet during an additional write test. Recheck before Parquet use. |
| 2026-12-27 | 0 | Acceptance checks passed in tabenv. PyArrow 20.0.0 pinned after successful pandas Parquet write/read with frame equality. pip check, git status, git ls-files and git check-ignore passed. | Phase 1 pending. |
| 2026-12-27 | 1 | Partial. python phase1_data.py and python phase1_data.py 31 verified credit-g (1000 rows, 20 features, folds 334/333/333). Two offline tests passed with scikit-learn 1.7.2. Pilot batch encountered DNS failures for remaining IDs in Codex. | Verify python phase1_data.py 31 1464 334 50 23 twice. |
| 2026-12-27 | 1 | python phase1_data.py 31 1464 334 50 23 reproduced 15 folds across 4,780 rows. All 11 hashes unchanged, row IDs disjoint, class counts balanced across folds, 3 tests passed. | Review repeated feature-label patterns across folds (1464, 334, 23) before benchmarking. Cohort size awaits timings. |
| 2026-12-27 | 1 | Two cached runs of data_preparation.main() with IDs 31 1464 334 50 23 preserved all 11 files byte-for-byte. Verified row IDs, class counts, missingness and 15 folds. All 3 unit tests passed. | Review 49, 111 and 30 distinct cross-fold feature-label patterns for IDs 1464, 334 and 23 respectively. |
| 2026-12-27 | 1 | Reviewed UCI sources and cached rows. ID 334 distinct-case dry run reproduced folds of 144 each, with class counts 97/47, 97/47 and 96/48. | Await subset decision. Frozen files unchanged. |
| 2026-12-27 | 1 | Approved ID 334 correction verified. Two cached runs of python data_preparation.py 31 1464 334 50 23 reproduced 15 folds across 4,611 rows. Four tests passed. | Final cohort size awaits pilot timings. |
| 2026-12-27 | 2 | Partial. python benchmark.py accounted for 75 CPU keys (30 scored, 45 unsupported). Restart skipped 75. ID 31 logistic fold 0 reproduced exactly. See results/cpu_pilot.md. | PyPI DNS blocked installation. Verify and pin boosting packages, then rerun the pilot. |
| 2026-12-27 | 2 | 60 valid scores. CatBoost and LightGBM verified and pinned. Restart skipped 75 keys. Six tests passed including retry behavior. | XGBoost 3.5.0 DLL blocked by Windows policy (4551). Verify an approved build, retry 15 failed folds and pin. |
| 2026-12-27 | 2 | Complete. XGBoost 3.0.5 imported and pinned. All 75 current runs scored with valid timings. python benchmark.py --retry-failed skipped 75. Six tests passed. | Phase 2 verified. |
| 2026-12-28 | 3 | Verified 14 transferred files, 15/15 T4 scores, unchanged restart, durable Drive output, seven local tests and 75 CPU skips. | Stop after GPU pilot. |
| 2026-12-28 | 3 review | All 14 archived files match the workspace. Notebook cells compile. Seven tests passed, CPU restart skipped 75, and simulated failed and unsupported attempts produced explicit records. GPU evidence comes from the saved T4 pilot. | Match the archived runner to a committed revision. No new GPU run performed. |
| 2026-12-28 | 4 | Verified 720/720 successful attempts and 240/240 complete candidates. Two equal rebuilds and ten passing tests. | Stop after Phase 4. |
| 2026-12-28 | 4 review | Scratch rebuild matched all five saved tables exactly. Verified 720 keys, 240 unique pairs, all raw score means and time medians, and 35 nonpilot groups. Ten tests passed. | Partial audit correctly withheld 40 outcomes but overwrote full output filenames in scratch. Isolate incomplete builds before rerunning partial audits. |
| 2026-12-28 | 5 | All 13 tests passed. Checked 525 outcomes, training-only neighbors and baseline decisions, oracle scores, budget compliance, final artifact reload and abstention. | Stop after Phase 5. |
| 2026-12-28 | 5 review | Recomputed all 525 decisions using saved overhead, verified 15 summaries and matched the final artifact to a full refit. All 13 tests passed. | A missing group ID in a modified copy allowed dataset 29 into both partitions. The frozen input is complete. Reject missing group IDs before evaluating new data. |
| 2026-12-28 | 5 fixes | Rejected missing, blank and inconsistent group labels. Reproduced and blocked the ID 29 case. Shared timing code. All 15 tests passed. Recomputed 525 outcomes across 34 holdouts and verified neighbor isolation. | Phase 5 complete. |
| 2026-12-28 | 5 recheck | All 15 tests passed. Independently verified 525 decisions across 34 holdouts using saved overheads, 15 summaries and the final selector refit. The selector met budget 158 times, exceeded it 42 times and abstained 10 times. | Frozen pilot IDs matched. In a test copy, consistently removing the pilot flag from ID 31 passed validation. Cross-check flags against PILOT_IDS before using modified input. |
| 2026-12-29 | 6 | CLI and live FastAPI digits demo passed. HTTP 200 and 422, no-fit abstention, plots rendered, walkthrough and README links checked. All 19 tests and pip check passed. Isolated Python 3.13.12 environment reproduced all three credit-g logistic scores exactly. Pilot flag validation now checks frozen IDs. | Phase 6 complete. |
| 2026-12-29 | 7.1 | TypeScript and Vite build passed. Both preview routes rendered in jsdom with correct navigation and actions. | Browser layout check pending. |
| 2026-12-29 | 7.2 | Titanic estimates matched the CLI. Both CSV imports returned HTTP 200. Build and jsdom checks passed. | Browser preview timed out. |
| 2026-12-29 | 7.3 | Production build and jsdom checks passed for Titanic, Digits, invalid files, setup and reset. | Local preview only. API integration belongs to Phase 7.4. |
| 2026-12-29 | 7.4 | 19 tests and build passed. jsdom with live FastAPI verified Titanic statistics and HTTP 422. Simulated network failure handled. | Real browser visual checks remain open. |
| 2026-12-29 | 7.5 | Build passed. Four live requests from jsdom verified Titanic and Digits, chart values, neighbor counts and budget edge cases. | Visual checks remain for Phase 7.6. |
| 2026-12-29 | 7.6 | Six Chromium viewport checks with live FastAPI, production build and 22 local Python tests passed (including three legacy tests overlapping the tracked suite). | Phase 7 complete. |
| 2026-12-30 | 8 | Validated 360 T4 boosting folds including 45 pilot folds. Local restart checks skip all 360. Refit on 1,080 folds after 34 holdouts. | 25 tests, frontend build and four API checks passed. 154/210 selector choices met budget including abstentions in the denominator. |
| 2026-12-30 | Review | Traced four additional one-second misses to GPU CatBoost. Reused column counts, exposed historical budget overruns and isolated partial audits. | 27 tests and production build passed. Replayed 210 unchanged selections at saved overhead. Verified Titanic at 390 and 1600 px. |
| 2026-12-30 | 9.1 | 28 tests and frontend build passed. Clean Python 3.13 environment passed pip check, health and Titanic multipart requests for both hardware modes and two origins. | Docker, remote CI and live deployment verification pending. |
| 2026-12-30 | 9.2–9.4 | Commit 71d05ac built on GitHub and deployed on Render Free in Singapore. Public health and two synthetic CSV requests returned 200. | CI smoke check exited 56. Local retry change awaits push and verification. Frontend pending. |
| 2026-12-30 | 9.3 | [Run 52653554244](https://github.com/himanshu22ye/TabPrism/actions/runs/52653554244) passed on cd541e0 including Docker health and CSV inference. | CI verified. |
| 2026-12-30 | 9.5 | [Live workspace](https://tabprism.vercel.app/workspace) reached Render. Titanic CPU ranked Logistic Regression first and GPU-enabled mobile ranked CatBoost first. Tiny budget abstained. | Direct workspace and landing page verified. |
| 2026-12-30 | 9.6 | Added README screenshots from the local production build. Verified the uploaded PDF shows the live CPU result for Algerian Forest Fires. | Render logs confirmed fresh startup and HTTP 200. Invalid uploads and idle wake-up await manual confirmation. |

Update this table only after performing actual work. Keep entries concise; a separate PROGRESS.md is not needed.

## Reference

Adapted from the existing TabPFN_Model_Selector_Build_Guide.md. The first release follows its latest six-phase scope, balanced accuracy, 5-dataset pilot, 30–40 dataset target, nearest-neighbor selector and laptop/Colab split.
