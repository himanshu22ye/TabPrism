import unittest
from unittest.mock import Mock, patch

import pandas as pd

from evaluate import compare, single_best, split_groups, summarize, validate
from gpu_boost import GPU_PARAMS, verify_device
from meta_features import boost_profiles
from selector import FEATURES, LIMITS, allowed_models, fit_selector, predict, rank, recommend


class SelectorTests(unittest.TestCase):
    def test_budget_warning_counts_only_strict_overruns(self):
        prediction = dict(time_s=0.5, neighbor_times=[0.25, 0.5, 0.75])
        with patch("selector.timed_predictions", return_value=([prediction], set(), 0.5, {})):
            result = recommend({}, None, None, 1)
        choice, = result["choices"]
        self.assertEqual(choice["neighbors_over_budget"], 1)
        self.assertNotIn("neighbor_times", choice)

    def test_training_fallback_rejected(self):
        estimator = Mock()
        estimator.get_booster.return_value.save_config.return_value = (
            '{"learner":{"generic_param":{"device":"cpu"}}}'
        )
        estimator.get_all_params.return_value = {"task_type": "CPU"}
        estimator.booster_.model_to_string.return_value = "[device_type: cpu]"
        for model in GPU_PARAMS:
            with self.subTest(model=model), self.assertRaises(RuntimeError):
                verify_device(model, estimator)

    def test_incomplete_export_rejected(self):
        rows = [dict(model=m, status="success", gpu_verified=False) for m in GPU_PARAMS]
        with self.assertRaisesRegex(ValueError, "all three"):
            boost_profiles(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Unverified"):
            boost_profiles(rows)

    def test_device_variants_rank_independently(self):
        profile = dict.fromkeys(FEATURES, 1)
        rows = [dict(profile, dataset_id=1, model=model, device=device, config_id=model,
                     hardware="fixture", available=True, eligible=True, completed_folds=3,
                     median_total_s=time, mean_balanced_accuracy=score)
                for model, device, time, score in [
                    ("xgboost", "cpu", 0.1, 0.8), ("xgboost_gpu", "cuda", 0.3, 0.9)]]
        selector = fit_selector(pd.DataFrame(rows))
        for gpu in [False, True]:
            allowed = allowed_models(profile, 501, gpu, selector)
            self.assertNotIn("tabpfn", allowed)
            predictions = predict(selector, profile, allowed)
            self.assertEqual(len(predictions), 2 if gpu else 1)
            self.assertEqual(predictions[0]["device"], "cuda" if gpu else "cpu")
            self.assertEqual(rank(predictions, 0.2, 0)[0][0]["device"], "cpu")

    def test_consistently_wrong_pilot_flag(self):
        history = pd.DataFrame(dict(dataset_id=[31, 31], group_id=["a", "a"],
                                    is_pilot=[False, False]))
        with self.assertRaisesRegex(ValueError, "Pilot flags"):
            validate(history)

    def test_invalid_group_metadata(self):
        history = pd.DataFrame(dict(dataset_id=[29, 29], group_id=["a", "a"],
                                    is_pilot=[False, False]))
        for value in [None, "", "  ", " a", "other"]:
            bad = history.copy()
            bad.loc[0, "group_id"] = value
            with self.assertRaisesRegex(ValueError, "[Gg]roup"):
                validate(bad)
            with self.assertRaises(ValueError):
                list(split_groups(bad))
        history.loc[0, "is_pilot"] = True
        with self.assertRaisesRegex(ValueError, "pilot"):
            list(split_groups(history))

    def test_related_sources_stay_together(self):
        history = pd.DataFrame(dict(dataset_id=[15, 1510, 29, 31],
                                    group_id=["a", "b", "c", "d"],
                                    is_pilot=[False, False, False, True]))
        splits = list(split_groups(history))
        self.assertEqual(len(splits), 2)
        for train, held in splits:
            self.assertEqual(15 in held.dataset_id.values, 1510 in held.dataset_id.values)
            self.assertFalse(set(train.dataset_id) & set(held.dataset_id))

    def test_group_isolation_and_complete_neighbors(self):
        rows = []
        for i in range(10):
            profile = dict.fromkeys(FEATURES, 1)
            profile["rows"] = 10000 if i >= 8 else i + 1
            rows.append(dict(profile, dataset_id=i, group_id=min(i, 8), is_pilot=i == 0,
                             model="forest", device="cpu", hardware="test", config_id="x",
                             available=i != 7, eligible=True, completed_folds=2 if i == 7 else 3,
                             median_total_s=i+1, mean_balanced_accuracy=i/10))
        history = pd.DataFrame(rows)
        splits = list(split_groups(history))
        self.assertEqual(len(splits), 8)
        train, held = splits[-1]
        self.assertEqual(set(held.dataset_id), {8, 9})
        selector = fit_selector(train)
        self.assertEqual(selector["center"][0], 4.5)
        prediction, = predict(selector, held.iloc[0], {"forest"})
        self.assertEqual(prediction["neighbors"], [6, 5, 4, 3, 2])
        self.assertAlmostEqual(prediction["score"], 0.4)
        self.assertEqual(prediction["time_s"], 5)

    def test_device_limits_and_overhead(self):
        selector = dict(limits=LIMITS, candidates={"tabpfn": {"device": "cuda"}})
        profile = dict(rows=15000, classes=10)
        self.assertIn("tabpfn", allowed_models(profile, 500, True, selector))
        for width, gpu in [(501, True), (500, False)]:
            self.assertNotIn("tabpfn", allowed_models(profile, width, gpu, selector))
        for key in ("rows", "classes"):
            larger = {**profile, key: profile[key]+1}
            self.assertNotIn("tabpfn", allowed_models(larger, 500, True, selector))
        self.assertTrue(rank([], 1, 0)[1])
        self.assertFalse(rank([dict(time_s=0.99)], 1, 0.02)[0])
        self.assertEqual(len(rank([dict(time_s=0.1)] * 5, 1, 0)[0]), 3)

    def test_regret_and_violations(self):
        data = pd.DataFrame(dict(model=["forest", "logistic", "tabpfn"],
                                 available=True, device=["cpu", "cpu", "cuda"],
                                 median_total_s=[1, 0.2, 0.3],
                                 mean_balanced_accuracy=[0.9, 0.7, 0.8]))
        self.assertEqual(single_best(data, False, 1, 0.01), "logistic")
        actual = data.set_index("model")
        predictions = [dict(model="logistic", time_s=0.1)]
        records = list(compare(actual, predictions, set(actual.index), 0.01, 1, "forest", True))
        self.assertAlmostEqual(records[0]["regret"], 0.1)
        self.assertEqual(records[1]["outcome"], "violation")
        self.assertIsNone(records[1]["regret"])
        summary = summarize(pd.DataFrame(records).assign(dataset_id=1, scenario="gpu", budget_s=1))
        self.assertTrue(summary.common_n.eq(0).all())
        self.assertEqual(summary.paired_n.sum(), 2)
        empty = list(compare(actual, [], set(actual.index), 0.01, 0.01, None, False))
        self.assertTrue(all(r["oracle"] is None and r["regret"] is None for r in empty))
        actual.loc["forest", "available"] = False
        failed = list(compare(actual, [], set(actual.index), 0, 1, "forest", False))
        self.assertEqual(failed[1]["outcome"], "failed")
