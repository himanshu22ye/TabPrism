"""Evaluate fixed selector rules on unseen groups, then refit for later use."""

import json
from statistics import median

import numpy as np
import pandas as pd

from benchmark import PILOT_IDS, ROOT, checksum, cohort_ids, load_dataset
from meta_features import GPU_PARAMS, MODELS, RESULTS
from selector import BUDGETS, FEATURES, K, LIMITS, fit_selector, rank, timed_predictions

SOURCE = RESULTS / "selector_dataset.parquet"
# Both OpenML descriptions cite the Wisconsin collection. Subject overlap is unknown.
RELATED = {"wisconsin-breast": [15, 1510]}


def validate_groups(history):
    groups = history.group_id.astype("string")
    if groups.isna().any() or groups.str.strip().eq("").any():
        raise ValueError("Missing or blank group ID")
    if groups.ne(groups.str.strip()).any():
        raise ValueError("Group IDs cannot contain surrounding whitespace")
    if history.is_pilot.isna().any() or not pd.api.types.is_bool_dtype(history.is_pilot):
        raise ValueError("Expected a boolean pilot flag on every row")
    if history.groupby("dataset_id")[["group_id", "is_pilot"]].nunique().ne(1).any().any():
        raise ValueError("Inconsistent dataset group or pilot flag")


def validate(history):
    validate_groups(history)
    if not history.is_pilot.eq(history.dataset_id.isin(PILOT_IDS)).all():
        raise ValueError("Pilot flags differ from the frozen pilot IDs")
    models = [*MODELS, *GPU_PARAMS] if history.model.isin(GPU_PARAMS).any() else MODELS
    expected = {(i, m) for i in cohort_ids() for m in models}
    if len(history) != len(expected) or set(zip(history.dataset_id, history.model)) != expected:
        raise ValueError("Incomplete or duplicated Phase 4 grid")
    if history.status.eq("missing").any():
        raise ValueError("Rebuild Phase 4 with the full GPU export")
    if history.groupby("model")[["device", "hardware", "config_id"]].nunique().ne(1).any().any():
        raise ValueError("Mixed candidate configurations")
    gpu = history.model.isin([*GPU_PARAMS, "tabpfn"])
    if not history.device.eq(gpu.map({True: "cuda", False: "cpu"})).all():
        raise ValueError("Wrong device for candidate")
    if history[FEATURES].isna().any().any():
        raise ValueError("Missing dataset profile values")
    if history.groupby("dataset_id")[FEATURES].nunique().ne(1).any().any():
        raise ValueError("Inconsistent dataset profile")
    ok = history[history.available]
    if not (ok.eligible & ok.completed_folds.eq(3) & ok.status.eq("success")).all():
        raise ValueError("Incomplete outcomes marked available")
    if not ok.mean_balanced_accuracy.between(0, 1).all():
        raise ValueError("Invalid scores")
    if not (ok.median_total_s.gt(0) & np.isfinite(ok.median_total_s)).all():
        raise ValueError("Invalid runtimes")


def split_groups(history):
    validate_groups(history)
    history = history.assign(group_id=history.group_id.astype("string"))
    for name, ids in RELATED.items():
        related = history.loc[history.dataset_id.isin(ids), "group_id"]
        history.loc[history.group_id.isin(related), "group_id"] = name
    pilots = set(history.loc[history.is_pilot, "group_id"])
    for group, held in history.groupby("group_id"):
        if group not in pilots:
            yield history[history.group_id != group], held


def single_best(train, gpu, budget, pilot_overhead):
    # Reward only scores delivered within budget, across all training datasets.
    rows = train if gpu else train[train.device == "cpu"]
    feasible = rows.available & (rows.median_total_s + pilot_overhead <= budget)
    scores = rows.loc[feasible].groupby("model").mean_balanced_accuracy.sum()
    return scores.idxmax() if len(scores) else None


def measured_predictions(selector, features, target, gpu):
    trials = [timed_predictions(selector, features, target, gpu) for _ in range(3)]
    predictions, allowed, overhead, _ = sorted(trials, key=lambda trial: trial[2])[1]
    return predictions, allowed, overhead


def compare(actual, predictions, allowed, overhead, budget, best, gpu):
    choices, reason = rank(predictions, budget, overhead)
    methods = {"selector": choices[0]["model"] if choices else None,
               "single_best": best if best in allowed else None}
    if gpu:
        methods["always_tabpfn"] = "tabpfn" if "tabpfn" in allowed else None

    feasible = actual[actual.index.isin(allowed) & actual.available
                      & (actual.median_total_s + overhead <= budget)]
    oracle = feasible.mean_balanced_accuracy.idxmax() if len(feasible) else None
    oracle_score = feasible.mean_balanced_accuracy.max() if oracle else None
    for method, model in methods.items():
        score = total = regret = None
        if model is None:
            outcome = "abstained"
        elif not actual.at[model, "available"]:
            outcome = "failed"
        else:
            score = actual.at[model, "mean_balanced_accuracy"]
            total = actual.at[model, "median_total_s"] + overhead
            if total > budget:
                outcome = "violation"
            else:
                outcome = "feasible"
                regret = oracle_score - score
        estimate = choices[0] if method == "selector" and choices else {}
        yield dict(method=method, model=model, outcome=outcome, actual_score=score,
                   total_s=total, overhead_s=overhead, oracle=oracle, oracle_score=oracle_score,
                   regret=regret, predicted_score=estimate.get("score"),
                   predicted_fold_s=estimate.get("time_s"),
                   neighbors=" ".join(map(str, estimate.get("neighbors", []))),
                   reason=reason if method == "selector" else "")


def summarize(details):
    rows = []
    for (scenario, budget), block in details.groupby(["scenario", "budget_s"]):
        common = block.groupby("dataset_id").regret.count() == block.method.nunique()
        selector = block[block.method == "selector"].set_index("dataset_id").regret
        for method, group in block.groupby("method"):
            shared = group[group.dataset_id.isin(common.index[common])]
            paired = group[group.regret.notna() & group.dataset_id.isin(selector.dropna().index)]
            counts = group.outcome.value_counts()
            rows.append(dict(scenario=scenario, budget_s=budget, method=method,
                             datasets=len(group), feasible=group.regret.count(),
                             coverage=group.regret.notna().mean(),
                             violations=counts.get("violation", 0),
                             failed=counts.get("failed", 0),
                             abstained=counts.get("abstained", 0),
                             no_oracle=group.oracle.isna().sum(),
                             mean_regret=group.regret.mean(), common_n=len(shared),
                             common_regret=shared.regret.mean(), paired_n=len(paired),
                             paired_regret=paired.regret.mean(),
                             paired_selector_regret=selector.loc[paired.dataset_id].mean()))
    return pd.DataFrame(rows)


def evaluate(history, manifest):
    pilots = history[history.is_pilot]
    pilot_fit = fit_selector(pilots)
    overheads = {False: [], True: []}
    for dataset_id in pilots.dataset_id.unique():
        x, y, _ = load_dataset(dict(manifest.loc[dataset_id], dataset_id=int(dataset_id)))
        for gpu in overheads:
            overheads[gpu].append(measured_predictions(pilot_fit, x, y, gpu)[2])
    reserve = {gpu: median(times) for gpu, times in overheads.items()}
    records = []
    for train, held in split_groups(history):
        selector = fit_selector(train)
        for dataset_id, rows in held.groupby("dataset_id"):
            features, target, _ = load_dataset(dict(manifest.loc[dataset_id], dataset_id=dataset_id))
            actual = rows.set_index("model")
            for gpu in (False, True):
                predictions, allowed, overhead = measured_predictions(selector, features, target, gpu)
                for budget in BUDGETS:
                    best = single_best(train, gpu, budget, reserve[gpu])
                    outcomes = compare(actual, predictions, allowed, overhead, budget, best, gpu)
                    for outcome in outcomes:
                        records.append(dict(dataset_id=dataset_id, group_id=rows.group_id.iloc[0],
                                            scenario="cpu_gpu" if gpu else "cpu",
                                            budget_s=budget, **outcome))
    return pd.DataFrame(records), reserve


def main():
    history = pd.read_parquet(SOURCE)
    validate(history)
    manifest = pd.read_csv(ROOT / "configs/datasets.csv").set_index("dataset_id")
    details, reserve = evaluate(history, manifest)
    summary = summarize(details)
    details.to_csv(RESULTS / "evaluation.csv", index=False)
    summary.to_csv(RESULTS / "evaluation_summary.csv", index=False)
    config = dict(features=FEATURES, k=K, budgets_s=BUDGETS, tabpfn_limits=LIMITS,
                  source_sha256=checksum(SOURCE), pilot_overhead_s=reserve,
                  distance="Euclidean after training-only standardization",
                  score="neighbor mean", runtime="neighbor median",
                  overhead="median of three profile and ranking times shared by all methods",
                  baseline="maximum sum of in-budget training scores with pilot overhead",
                  related_groups=RELATED,
                  validation="leave one nonpilot group out, pilots included in training")
    (RESULTS / "evaluation_config.json").write_text(json.dumps(config, indent=2))
    final = fit_selector(history)
    comparison = history[history.available].groupby(["model", "hardware"]).agg(
        datasets=("dataset_id", "size"), mean_score=("mean_balanced_accuracy", "mean"),
        median_seconds=("median_total_s", "median"),
    )
    comparison.to_csv(RESULTS / "model_comparison.csv")
    (RESULTS / "selector.json").write_text(json.dumps(final, allow_nan=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
