# TabPrism

[Live demo](https://tabprism.vercel.app/) · [Analysis workspace](https://tabprism.vercel.app/workspace) · [API docs](https://tabprism-api.onrender.com/docs)

[![Build and tests](https://github.com/himanshu22ye/TabPrism/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu22ye/TabPrism/actions/workflows/ci.yml)

**TabPrism recommends classifiers for a labeled CSV based on your time budget and available hardware.** It estimates balanced accuracy and runtime from similar datasets so you can decide which models to train first.

![TabPrism overview with a sample recommendation and benchmark counts](docs/overview.png)

## Try it online

1. Open the [workspace](https://tabprism.vercel.app/workspace) and choose a labeled UTF-8 CSV up to 10 MiB.
2. Select the column you want to predict. Each class needs at least three examples.
3. Set a time budget in seconds per validation fold and choose **CPU only** or **CPU + GPU**.
4. Click **Analyze dataset** to compare up to three recommendations. Expand **Why this recommendation?** to see which datasets informed the estimates.

The preview stays in your browser. Analysis sends the full CSV to the API, so use non-sensitive data. The first request after inactivity can take longer while the server starts.

<details>
<summary>CSV requirements and limitations</summary>

Use a UTF-8 comma-separated CSV up to 10 MiB with a unique header and a single classification target. Numeric class codes are treated as labels. Each class needs at least three rows. Missing features are permitted, but blank targets, infinite feature values, entirely empty feature columns and the reserved column `row_id` are rejected. Remove identifiers before uploading. The demo assumes independent rows and uses pandas type inference. Numeric category codes in feature columns may be treated as continuous. Regression, time series and grouped prediction are outside scope.

</details>

## What you can compare

- **CPU models** include Logistic Regression, Random Forest, XGBoost, CatBoost and LightGBM.
- **GPU access** adds eligible Tesla T4 configurations for TabPFN, XGBoost, CatBoost and LightGBM. CPU options remain eligible.
- **Budget warnings** show when similar datasets exceeded your limit. If no estimate fits, TabPrism explains why it returned an empty shortlist.

## Titanic example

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

## How it works

```mermaid
flowchart LR
    A[OpenML datasets] --> B[CPU and T4 benchmarks]
    B --> C[Saved selector]
    D[Labeled CSV] --> E[Dataset profile]
    C --> F[Nearest datasets]
    E --> F
    F --> G[Filter and rank]
    G --> H[Up to three choices]
```

1. **Benchmark** six classifiers across nine hardware configurations on 40 OpenML datasets. Three stratified folds per configuration give 1,080 measurements.
2. **Profile** the uploaded data using nine characteristics, including dataset size, missing values and class balance.
3. **Find neighbors** using Euclidean distance between standardized profiles. Each candidate uses up to five similar datasets with complete results.
4. **Estimate** balanced accuracy from the neighbors' mean scores and runtime from their median fold times. Balanced accuracy gives each class equal weight.
5. **Rank** eligible candidates by estimated accuracy within the budget, including profiling and selection time. Faster estimates win ties.

The API loads a [saved selector](results/selector.json). It can recommend a GPU model without training anything or starting a GPU session.

## Benchmark results

TabPrism met the budget on **154 of 210 held-out requests** across 35 datasets, two hardware settings and three budgets. It exceeded the limit 46 times and returned no recommendation 10 times.

At one second on CPU, TabPrism met the budget on 29 of 35 datasets. A baseline that picked one model for every dataset met it on 33. On the 29 datasets where both fit, TabPrism was closer to the best feasible model on average, with a balanced accuracy gap of 3.86 percentage points versus 6.39.

The benchmark covers a small set of classification tasks. Runtime depends on hardware, and similar datasets can behave differently. Validate the shortlist on your own data.

[Benchmark plots and evaluation methodology](docs/REPRODUCIBILITY.md#results-and-limitations) · [Model comparison](results/model_comparison.csv) · [Evaluation summary](results/evaluation_summary.csv)

## Tech stack

| Layer | Tools |
|---|---|
| Benchmarking and selection | Python, pandas, NumPy, scikit-learn, OpenML |
| API | FastAPI, Uvicorn |
| Web interface | React, TypeScript, Vite |
| Build and hosting | GitHub Actions, Docker, Render, Vercel |

## Run locally

Use Python 3.13, Node.js 24 and npm. These PowerShell commands install the development dependencies, including the tools that generate the demo CSVs. No GPU or benchmark download is required.

**Terminal 1** — Clone the project and start FastAPI.

```powershell
git clone https://github.com/himanshu22ye/TabPrism.git
cd TabPrism
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --port 8000
```

**Terminal 2** — From the repository root, start the web interface.

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open the address printed by Vite, usually [localhost:5173](http://localhost:5173). Keep both terminals running. For a smaller API-only installation, see the [Docker instructions](docs/DEPLOYMENT.md).

## CLI and API examples

In another PowerShell terminal at the repository root, generate the example files and request a recommendation. Digits ships with scikit-learn. The first Titanic download requires internet access.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py demo_data.py
& $py cli.py data/titanic.csv --target survived --budget 6
& $py cli.py data/digits.csv --target target --budget 6 --gpu
```

The running API accepts the same settings as multipart form data at [POST /recommend](http://127.0.0.1:8000/docs).

```powershell
curl.exe -F "file=@data/digits.csv" -F "target=target" -F "budget=6" -F "gpu=true" http://127.0.0.1:8000/recommend
```

The response includes a dataset `profile` and ranked `choices`. If no model fits, `choices` is empty and `reason` explains why. Invalid input returns HTTP 422.

## Documentation

- [Source walkthrough](PROJECT_WALKTHROUGH.md) explains the code and the selection algorithm.
- [Reproducibility guide](docs/REPRODUCIBILITY.md) covers data preparation, CPU and Colab runs, evaluation and limitations.
- [Deployment guide](docs/DEPLOYMENT.md) covers Docker, GitHub Actions, Render and Vercel.
- [Project plan](PROJECT_PLAN.md) records development milestones and verification results.
