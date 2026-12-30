import unittest

import pandas as pd

from meta_features import describe, index_runs, meta_features, summarize


class MetaFeaturesTests(unittest.TestCase):
    def test_encoded_width_excludes_missing_and_unused_categories(self):
        data = pd.DataFrame({"x": [1, 2, 3], "color": pd.Categorical(
            ["red", None, "blue"], categories=["red", "blue", "green"])})
        labels = pd.Series([1, 1, 0])
        self.assertEqual(describe(data, labels)[1], 3)
        self.assertEqual(describe(data[["x"]], labels)[1], 1)

    def test_labeled_profile(self):
        features = pd.DataFrame({"a": [1, 2, None, 1], "b": ["a", "b", "c", "c"]})
        target = pd.Series(pd.Categorical(["a", "a", "b", "a"], categories=list("abc")))
        profile = meta_features(features, target)
        self.assertEqual(profile["classes"], 2)
        self.assertEqual(profile["minority_share"], 0.25)
        self.assertEqual(profile["categorical_share"], 0.5)
        self.assertEqual(profile["missing_share"], 0.125)
        self.assertEqual(profile["cardinality_mean"], 2.5)

    def test_complete_and_incomplete_candidates(self):
        runs = pd.DataFrame(dict(
            dataset_id=1, model="forest", device="cpu", hardware="test", config_id="abc",
            status="success", fold=[0, 1, 2], score=[0.5, 0.75, 1.0],
            fit_s=[1, 2, 5], predict_s=[3, 1, 2],
        ))
        result = summarize(runs).iloc[0]
        self.assertEqual(result.mean_balanced_accuracy, 0.75)
        self.assertEqual(result.median_total_s, 4)
        for status in ["missing", "unsupported", "failed"]:
            runs.loc[1, "status"] = status
            result = summarize(runs).iloc[0]
            self.assertEqual(result.completed_folds, 2)
            self.assertFalse(result.available)
            self.assertTrue(pd.isna(result.mean_balanced_accuracy))
            self.assertTrue(pd.isna(result.median_total_s))
            self.assertEqual(result.status, status)

    def test_bad_shards_are_rejected(self):
        manifest = pd.DataFrame({"checksum": ["frozen"]}, index=[1])
        profile = {"forest": dict(hardware="cpu1", config_id="v1")}
        row = dict(dataset_id=1, model="forest", fold=0, status="success", error="",
                   checksum="frozen", score=0.5, fit_s=1, predict_s=1, **profile["forest"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_runs([row, row], profile, manifest)
        for bad in [dict(score=float("nan")), dict(fit_s=0), dict(hardware="cpu2"),
                    dict(checksum="other"), dict(config_id="v2"), dict(fold=3)]:
            with self.assertRaises(ValueError):
                index_runs([{**row, **bad}], profile, manifest)
