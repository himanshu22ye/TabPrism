# TabPrism

[Live demo](https://tabprism.vercel.app/) · [Analysis workspace](https://tabprism.vercel.app/workspace) · [API docs](https://tabprism-api.onrender.com/docs)

[![Build and tests](https://github.com/himanshu22ye/TabPrism/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu22ye/TabPrism/actions/workflows/ci.yml)

Which classifier should you try first if you have six seconds per validation fold and only a CPU? TabPrism compares your labeled CSV with similar datasets and ranks up to three model and hardware combinations by estimated balanced accuracy. It uses historical measurements, so you can explore different budgets without training a model.

**40 OpenML datasets · 6 classifiers · 9 hardware configurations · 1,080 measured folds**

![TabPrism overview with an example shortlist and benchmark counts](docs/overview.png)

## Try the live demo

1. Open the [workspace](https://tabprism.vercel.app/workspace) and choose a non-sensitive, labeled UTF-8 CSV up to 10 MiB. Each class needs at least three examples.
2. Choose the target column, set the seconds available per fold and select **CPU only** or **CPU + GPU**.
3. Select **Analyze dataset**. Open **Why this recommendation?** to inspect the neighboring OpenML datasets and the benchmark hardware.

The preview runs in your browser. Analysis sends the CSV to the API. The first request after inactivity can take longer while the free backend starts.

### What changes when a GPU is available?

These are estimates for the same seven-feature [Titanic demo](demo_data.py), predicting `survived` with a six-second budget.

| Available hardware | Top recommendation | Estimated balanced accuracy | Estimated time per fold |
|---|---|---:|---:|
| CPU only | Logistic Regression | 79.28% | 0.046 s |
| CPU + GPU | CatBoost on a Tesla T4 | 79.94% | 0.657 s |

The estimated gain is 0.66 percentage points. Logistic Regression is much faster in this example. Validate both on your own splits before choosing. Enabling GPU adds options and still allows CPU models to win.

<details>
<summary>View the Titanic workspace screenshot</summary>

![Titanic dataset preview, GPU CatBoost recommendation, ranked alternatives and dataset statistics](docs/workspace.png)

</details>

## How a recommendation works

The offline benchmark measures each configuration on the same three stratified folds per dataset. The deployed API loads the resulting [selector artifact](results/selector.json). It needs neither the original training rows nor a GPU.

| Classifier | CPU | Tesla T4 |
|---|:---:|:---:|
| Logistic Regression | Yes | — |
| Random Forest | Yes | — |
| XGBoost | Yes | Yes |
| CatBoost | Yes | Yes |
| LightGBM | Yes | Yes |
| TabPFN | — | Yes |

```mermaid
flowchart TD
    A[OpenML inputs] --> B[Shared stratified folds]
    B --> C[CPU and T4 benchmarks]
    C --> D[Candidate outcomes]
    A --> E[Dataset profiles]
    D --> F[Selector dataset]
    E --> F
    F --> G[Grouped evaluation]
    G --> H[Refit on 40 profiles]
    I[New CSV via CLI or API] --> J[Validate and profile]
    J --> K[Find neighbors and rank]
    H --> K
    K --> L[Up to three choices]
```

1. **Profile.** `describe` in [selector.py](selector.py) measures row and feature counts, missing and categorical shares, mean/median/maximum distinct counts per feature, number of classes and smallest class share. Labels are needed for the last two values.
2. **Find comparable datasets.** [selector.py](selector.py) standardizes these nine numbers using the training mean and standard deviation. A constant field uses a scale of one. Euclidean distance finds up to five nearest datasets with complete results for each candidate.
3. **Predict.** Average the neighbors' balanced accuracy scores and take the median of their fold times. Balanced accuracy is the average recall across classes. A fold trains on about two thirds of the rows and predicts on the other third.
4. **Rank.** Filter by device and input size. TabPFN is limited to 10,000 training rows, 500 encoded columns and 10 classes. Estimate the encoded width conservatively from the full input. Keep candidates whose predicted time plus profiling and ranking overhead fits the budget. Break score ties by faster runtime and then name.
5. **Serve.** [cli.py](cli.py) parses and validates the CSV. [api.py](api.py) calls the same function. The saved selector holds standardized profiles and historical outcomes. It contains no raw training rows.

The CLI and API return `neighbors_over_budget` for each choice. It counts neighboring datasets whose measured median fold time plus the current request's overhead exceeds the budget. The workspace flags this for the top choice. This count is descriptive and does not estimate a probability.

## Results and limitations

Across 35 held-out datasets, two hardware scenarios and three budgets, TabPrism met the budget on **154 of 210 requests**. It exceeded the budget 46 times and returned no recommendation 10 times. A predicted runtime is an estimate, so the workspace warns when similar datasets ran over budget.

![Mean balanced accuracy and median fold runtime](results/performance.png)

The [model comparison](results/model_comparison.csv) summarizes 40 dataset-level scores and median fold times per model. The five CPU candidates used a single thread on AMD Family 23. TabPFN and the three GPU boosting configurations trained on a Colab Tesla T4. XGBoost received CPU inputs for prediction, so its timing includes the DMatrix fallback. The measured times include preprocessing and exclude setup, uploads and file parsing. They are hardware-specific estimates for this workload, not full-training or wall-clock guarantees.

![Coverage and regret for the selector and baselines](results/evaluation.png)

[Evaluation](evaluate.py) holds out each nonpilot group in turn, fitting the scaler and choosing Single Best using only training data. IDs 15 and 1510 stay together because overlap between Wisconsin sources is uncertain. All five pilot datasets stay in training. The final selector is refitted on all 40 datasets only after evaluation.

| One-second scenario | Method | Within budget | Mean regret on common datasets |
|---|---|---:|---:|
| CPU, 29 common | TabPrism | 29/35 | 0.0386 |
| CPU, 29 common | Single Best | 33/35 | 0.0639 |
| CPU + T4, 23 common | TabPrism | 24/35 | 0.0206 |
| CPU + T4, 23 common | Single Best | 34/35 | 0.0472 |
| CPU + T4, 23 common | Always TabPFN | 26/35 | 0.0136 |

Regret is the best measured feasible balanced accuracy minus the chosen model's measured score. Lower is better. The common set includes only datasets where all compared methods met the budget. Single Best maximizes the sum of in-budget training scores using a pilot overhead reserve. Always TabPFN chooses TabPFN whenever supported. All policies pay the same measured profiling and ranking overhead in evaluation.

The selector had lower regret than Single Best on the shared one-second CPU cases, but Single Best met the budget more often. At six seconds on CPU, Single Best also had lower common regret. The small cohort, possible TabPFN pretraining overlap, repeated observations and unmeasured dataset properties such as noise limit generalization.

See [525 method outcomes](results/evaluation.csv), [15 comparisons](results/evaluation_summary.csv) and [evaluation settings](results/evaluation_config.json). Open [results.ipynb](notebooks/results.ipynb) with the tabenv kernel to redraw both figures using the checked-in CSVs.

### Why budget coverage changed

Compared with the six-configuration evaluation, four outcomes changed from feasible to over budget. All were one-second CPU + T4 requests on OpenML IDs 24, 43, 53 and 61. GPU CatBoost displaced CPU LightGBM three times and TabPFN once. Its predicted fold times were 0.64–0.76 seconds and measured totals including overhead were 1.17–2.16 seconds. We kept the original ranking rule to avoid tuning on the held-out datasets.

## Try it locally

Use PowerShell in the repository root. The tested CPU environment uses Python 3.13.12. Skip creation if you already have `tabenv`. The demo uses the checked-in [selector](results/selector.json) and works without the OpenML cache, a GPU or a Colab session.

```powershell
conda create --prefix .\tabenv python=3.13.12 pip
$py = ".\tabenv\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m unittest discover -s tests
```

[Local pins](requirements.txt) include scikit-learn 1.7.2, XGBoost 3.0.5, FastAPI 0.170.1 and Matplotlib 3.11.2. The [Colab environment](requirements-gpu.txt) uses Python 3.12, Torch 2.6.0 and TabPFN 2.0.9. Keep these environments separate.

### Run the web app

After the Python setup above, keep two PowerShell terminals open. Start both in the repository root.

**Terminal 1 — FastAPI**

```powershell
.\tabenv\python.exe -m uvicorn api:app --port 8000
```

Wait for application startup to complete.

**Terminal 2 — Frontend** (Node.js 24 and npm)

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Run `npm.cmd ci` on first setup or after dependencies change. Open the URL printed by Vite (usually http://localhost:5173). Swagger UI is optional. If the terminal reports ECONNREFUSED on port 8000, check Terminal 1.

The landing page shows a fixed Titanic example and historical benchmarks. In **Workspace**, select a UTF-8 CSV up to 10 MiB. The first five rows preview locally. Choose the target, seconds per fold and hardware. CPU + GPU adds eligible T4 measurements for TabPFN, CatBoost, LightGBM and XGBoost. The same boosting library can appear twice with different training devices. Uploading a CSV starts no training.

**Analyze dataset** sends the full file to `POST /recommend`. Review the ranked estimates, switch between accuracy and runtime, and expand **Why this recommendation?** for benchmark hardware and similar datasets. The dataset overview remains available when no model fits.

### Command line

Run `python demo_data.py` in the activated environment to prepare both examples.
Digits comes bundled with scikit-learn. The first [Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)
download needs internet access. It keeps seven predictors and the `survived` target,
excluding `alive` because it gives away the answer. Existing CSVs are preserved.
Add `--gpu` to include the Tesla T4 profile.

```powershell
& $py demo_data.py
& $py cli.py data/titanic.csv --target survived --budget 6
& $py cli.py data/digits.csv --target target --budget 6
& $py cli.py data/digits.csv --target target --budget 6 --gpu
```

The GPU-enabled example ranked TabPFN first with an estimated balanced accuracy of 0.756 and an estimated fold time of 0.523 seconds. These are predictions from similar datasets. No accuracy was measured on digits. The API and CLI include the nine dataset statistics in `profile`, even when no model fits. Each choice includes its rank, hardware, device and neighbor IDs. A valid request that cannot fit returns an empty `choices` list and a `reason`.

### Local API

Run `& $py -m uvicorn api:app --host 127.0.0.1 --port 8000`. Open [interactive API docs](http://127.0.0.1:8000/docs) and try **POST /recommend** or use another terminal.

```powershell
curl.exe -F "file=@data/digits.csv" -F "target=target" -F "budget=6" -F "gpu=true" http://127.0.0.1:8000/recommend
```

The API expects multipart form data. Budget is a positive finite number of seconds. GPU defaults to false. Invalid requests return HTTP 422. The CLI reports input errors on stderr and exits with code 2.

Use a UTF-8 comma-separated CSV up to 10 MiB with a unique header and a single classification target. Numeric class codes are treated as labels. Each class needs at least three rows. Missing features are permitted, but blank targets, infinite feature values, entirely empty feature columns and the reserved column `row_id` are rejected. Remove identifiers before uploading. The demo assumes independent rows and uses pandas type inference. Numeric category codes in feature columns may be treated as continuous. Regression, time series and grouped prediction are outside scope.

### Frontend smoke check

- Run `npm.cmd run build` in `frontend` to type-check and build the site.
- At desktop and phone widths, tab through navigation and open each section. Check the headings remain visible and only wide tables scroll horizontally.
- Try Titanic with `survived`, 6 seconds and CPU only. Switch to Digits with `target` and CPU + GPU. Confirm the target is visible and settings changes clear old results.
- Set the budget to 0 to check validation, then 0.000001 to check the no-fit message. Reset to clear the file.

## Deploy from GitHub

```mermaid
flowchart LR
    Repo[GitHub main] --> CI[GitHub Actions]
    Repo --> UI[React and Vite on Vercel]
    Repo -->|Manual Docker deploy| API[FastAPI on Render]
    UI -->|CSV and settings| API
    API -->|Ranked estimates| UI
    API --> Model[selector.json]
```

The [live API documentation](https://tabprism-api.onrender.com/docs) and [health endpoint](https://tabprism-api.onrender.com/health) run on Render Free in Singapore. This service was created from the public Git URL. Deploy new commits manually from Render unless automatic deploys are configured later.

The browser sends the CSV directly to FastAPI. The API reads up to 10 MiB of CSV plus one byte for the size check, and does not save uploads in the project. Multipart processing can use temporary disk space. Use public or synthetic data for demos. CORS controls browser access to responses and does not authenticate callers.

1. From the repository root, run `docker build -t tabprism .` and `docker run --rm -p 8000:8000 tabprism`. Check `http://localhost:8000/health` and use the Vite dev server as above. The container uses [requirements-prod.txt](requirements-prod.txt) and the committed selector. It needs no raw datasets, training packages or GPU.
2. On Render, use [render.yaml](render.yaml) to create a free Docker web service. Set `FRONTEND_ORIGIN` to the exact production frontend origin including HTTPS. Update it once the final Vercel address is known. Verify `GET /health` returns `{"status":"ok"}`.
3. On Vercel, import the same repository using the **repository root** and Other preset. [vercel.json](vercel.json) runs the frontend build and serves `frontend/dist`. The build reads two CSVs under `results/`. Set `VITE_API_URL` to the Render HTTPS origin and redeploy after changes. Leave it empty during local development.
4. Refresh `/workspace` directly, upload the Titanic demo, select `survived` and compare CPU and CPU + GPU with a six-second budget. Also check invalid input, a tiny budget, and mobile layout. The first request after inactivity can take longer.

[GitHub Actions](.github/workflows/ci.yml) runs the tests, frontend build, Docker build and a real multipart request on pushes and pull requests.

## Reproduce the experiments

The [manifest](configs/datasets.csv) is the exact cohort of 40 datasets and 58,454 rows. It records source IDs, target columns, versions, group IDs and checksums. Raw data and benchmark shards are excluded from Git. OpenML access is required for a fresh download. Keep the published pins and check the manifest if a source changes.

### Phase 1 - Prepare the pilot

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

### Phase 2 - CPU pilot

Use the same prepared rows and folds for every candidate. For ID 334, keep
only the first occurrence of each feature-label pair (432 distinct cases). Report mean balanced
accuracy and median fit plus prediction seconds over three successful folds.
Time preprocessing with fitting and validation transforms with prediction.
Record hardware and failures. Use one CPU job and one thread per model.
Start with Logistic Regression (max_iter=1000), Random Forest (100 trees),
CatBoost (100 iterations), LightGBM and XGBoost (100 estimators each), seed
42 where supported. Keep remaining defaults fixed by version.

### Phase 3 - TabPFN pilot

Use TabPFN
only on a compatible Colab GPU with a pinned checkpoint. Mark candidates
unsupported if their documented row, feature or class limits are exceeded.
Verify exact limits with the chosen checkpoint before GPU runs. Freeze the
main cohort after measuring pilot throughput.


### Phase 4 - Main benchmark and meta-dataset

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
   `--partial` writes an incomplete CPU audit under `results/runs/partial/` and exits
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

### Phase 5 - Model selection and held-out evaluation

Run `& $py evaluate.py` to evaluate the original six configurations. For each of 34 holdouts, the selector learns the scaling of nine dataset characteristics from the training groups and finds up to five similar datasets per candidate. It estimates balanced accuracy and fold time, then ranks the options that fit the budget.

The script compares recommendations with Single Best and, where GPU access is available, Always TabPFN. It writes the [evaluation summary](results/evaluation_summary.csv) and refits [selector.json](results/selector.json) on all 40 datasets. **This replaces the saved evaluation and selector.** To reproduce the current nine-configuration release directly, complete Phase 8 before running the evaluation.

### Phase 6 - CLI, API and reproducibility

The [command line](#command-line) and [local API](#local-api) both use `recommend_csv` in [cli.py](cli.py). Try the same labeled CSV through both interfaces and compare the ranked choices. See the [source walkthrough](PROJECT_WALKTHROUGH.md) for a worked example.

#### Clean three-fold check

Use a fresh short directory name on Windows. Start from the project root with the frozen credit-g inputs prepared above. This smaller environment only needs the logistic regression dependencies. The output directory is separate from the original shards.

```powershell
& $py -m venv data/verify6
$clean = ".\data\verify6\Scripts\python.exe"
& $clean -m pip install numpy==2.5.5 pandas==3.1.2 scikit-learn==1.7.2 pyarrow==20.0.0 scipy==1.18.1 threadpoolctl==3.8.0 joblib==1.6.0
& $clean -m pip check
& $clean benchmark.py --dataset 31 --model logistic --output data/verify6/runs
Get-ChildItem data/verify6/runs/*.json | ForEach-Object { Get-Content $_ -Raw | ConvertFrom-Json } | Sort-Object fold | Select-Object fold,score,status
```

Reference balanced accuracies for folds 0, 1 and 2 are 0.63880342, 0.65633047 and 0.69206009. Timing depends on system load and hardware.

### Phase 7 - Web application

[Run the web app](#run-the-web-app) to test the React and TypeScript frontend. The workspace previews five rows locally, then sends the file, target, time budget and hardware choice to `POST /recommend` when you select **Analyze dataset**. It displays the dataset profile, model comparison and neighboring datasets behind each estimate.

Use the [frontend smoke check](#frontend-smoke-check) to verify the upload, validation, results and responsive layout.

### Phase 8 - GPU boosting

Run `python prepare_colab.py --boost` after preparing the full cohort. Upload `tabprism_boost.zip` to My Drive and check the expected digest in [boost_colab.ipynb](notebooks/boost_colab.ipynb). On a T4, run the setup and five-dataset pilot before the full cohort. The notebook builds LightGBM for compute capability 7.5 and uses a noninteractive plotting backend. It checks all 360 folds and verifies restart before exporting.

Save the archive under `results/runs/` alongside the original TabPFN archive. Run `python meta_features.py --boost results/runs/boost_gpu.zip` before evaluation. Omitting `--boost` recreates the original six-candidate grid.

Run `& $py evaluate.py` again to include the GPU variants of XGBoost, CatBoost and LightGBM. The expanded benchmark covers 40 datasets × 9 configurations × 3 folds = 1,080 runs. Rerun [results.ipynb](notebooks/results.ipynb) to refresh the figures. Measured overhead can affect decisions near a budget boundary.

### Phase 9 - Production deployment

Follow [Deploy from GitHub](#deploy-from-github) to serve the saved selector through Docker and FastAPI on Render and publish the frontend on Vercel. Verify the [health endpoint](https://tabprism-api.onrender.com/health) and submit a demo CSV in the [live workspace](https://tabprism.vercel.app/workspace).
