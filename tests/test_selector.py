import unittest

import pandas as pd

from evaluate import compare, single_best, split_groups, summarize, validate
from selector import FEATURES, LIMITS, allowed_models, fit_selector, predict, rank


class SelectorTests(unittest.TestCase):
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
        profile = dict(rows=15000, classes=10)
        self.assertIn("tabpfn", allowed_models(profile, 500, True, LIMITS))
        for width, gpu in [(501, True), (500, False)]:
            self.assertNotIn("tabpfn", allowed_models(profile, width, gpu, LIMITS))
        for key in ("rows", "classes"):
            larger = {**profile, key: profile[key]+1}
            self.assertNotIn("tabpfn", allowed_models(larger, 500, True, LIMITS))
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
