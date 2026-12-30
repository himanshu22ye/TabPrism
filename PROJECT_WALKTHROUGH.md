# TabPrism source walkthrough

## Start with a question

Suppose you have a labeled table and one second for a benchmark fold. Which classifier should you try first? TabPrism estimates this from past experiments. It predicts how a **model** might perform on a **dataset**. The classifier you eventually train predicts a label for an individual row.

## Follow one dataset from source to results

1. Open [the manifest](configs/datasets.csv) and find OpenML ID 31, credit-g. There are 1,000 rows, 20 features and two labels. The minority class has 300 rows, so its share is 0.30.
2. Read [data_preparation.py](data_preparation.py), starting at `prepare_dataset`. It checks the target, assigns stable row IDs and uses `make_folds` to create three stratified splits. Stratification keeps label proportions similar. Seed 42 fixes the shuffle. Checksums guard against substituting a changed file.
3. In [benchmark.py](benchmark.py), `load_dataset` removes the label and row ID. For fold 0 of credit-g, 666 rows train the classifier and 334 test it. `evaluate` learns medians, category frequencies and one-hot columns only from training rows. Logistic regression also standardizes numeric columns.
4. Balanced accuracy averages recall across classes. If a two-class model gets every majority example right and every minority example wrong, its balanced accuracy is (1 + 0) / 2 = 0.5. This makes the minority class visible even when raw accuracy looks good.
5. `save` writes a temporary file and then replaces the final JSON. `completed` checks the dataset checksum, model settings, fold and measurements before skipping work. A different configuration can have its own records.
6. [prepare_colab.py](prepare_colab.py) packages the same inputs for [Colab](notebooks/tabpfn_colab.ipynb). TabPFN uses a pretrained transformer conditioned on training examples. Predictions can involve significant computation. CUDA synchronization waits for queued GPU work before reading the clock.

## Turn 1,080 experiments into 360 outcomes

In [meta_features.py](meta_features.py), read `index_runs`, `summarize` and `build`. [gpu_boost.py](gpu_boost.py) reuses the original training folds and preprocessing for three T4 variants. It checks the fitted device before accepting a score. Five CPU configurations and four GPU configurations give 40 × 9 × 3 = 1,080 folds. Aggregating three successful folds per configuration gives 360 outcomes across 40 dataset profiles.

For credit-g logistic regression, the three balanced accuracies are approximately 0.638803, 0.656330 and 0.692060. Their mean is about 0.662398. For time, add fit and prediction seconds **within each fold**, then take the middle of those three totals. An incomplete result has no summary target. Averaging only easy folds could reward a failing model.

## Read the selector like a prediction trace

The nine columns in `FEATURES` in [selector.py](selector.py) describe the dataset. Cardinality means the count of distinct nonmissing values in one column. We summarize those counts by mean, median and maximum. Target class counts are available because the input must be labeled.

`fit_selector` keeps one profile per historical dataset. Each field is centered and divided by its training standard deviation. A field that never changes gets a divisor of one. Otherwise a difference of 1,000 rows could overwhelm a difference of 0.3 in missing share simply because the units differ.

The key calculation in `predict` is:

```python
distances = np.linalg.norm(np.asarray(selector["profiles"]) - query, axis=1)
```

Think of each row as a point in nine dimensions. Subtract the new standardized point, square the differences, add them across each row and take the square root. A shorter distance means a more similar profile. For each candidate, ignore datasets without complete evidence and keep up to five neighbors. Their average score and median time are predictions.

`rank` keeps an estimate only when predicted fold time plus measured overhead fits the budget. An empty list is an intentional abstention. For the README digits example, the GPU-enabled result used OpenML neighbors 9, 35, 40691, 14 and 41 for TabPFN. These datasets have different subject matter. Structural similarity alone cannot capture every predictive relationship.

## Understand the two levels of testing

The three row folds ask how each candidate performs within a dataset. [evaluate.py](evaluate.py) asks whether the selector works on an unseen dataset group. It holds out the entire group before fitting the scaler, finding neighbors or choosing Single Best. The two Wisconsin datasets leave together. Five pilots are available for training but excluded from headline scoring.

The feasible oracle sees measured results and chooses the highest score that met the budget. It is an upper reference. If the oracle scores 0.90 and a feasible choice scores 0.86, regret is 0.04. A timeout has no valid regret. Always inspect coverage alongside regret because a method can look strong by succeeding only on easy cases.

The evaluation files describe held-out predictions. The exported selector is subsequently refitted using all 40 profiles. Running that final selector on a benchmark dataset can retrieve the dataset itself, so it cannot replace held-out evaluation.

## Trace a real request

Start with [cli.py](cli.py) and follow `recommend_csv` to [selector.py](selector.py). The API in [api.py](api.py) passes the uploaded stream to exactly that function. A GPU flag changes candidate eligibility only. Neither interface starts a GPU or trains a model.

For practice, try the same CSV with GPU disabled and enabled, then lower the budget. Inspect the estimated seconds, neighbor IDs and the abstention reason. Run the [demo tests](tests/test_demo.py) to see how malformed data is handled.
