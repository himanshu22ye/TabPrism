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

The initial requirements are unpinned pending successful import checks.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap and verification criteria.
