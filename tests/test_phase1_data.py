import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.datasets import load_iris

import data_preparation as phase


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.source = load_iris(as_frame=True)
        self.source.target = self.source.target.astype("category")
        self.source.details = {"name": "iris", "version": "local-test"}

    def test_cache_and_splits(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            phase, "ROOT", Path(folder)
        ), patch("sklearn.datasets.fetch_openml", return_value=self.source) as fetch:
            with patch("sys.argv", ["phase1_data.py", "61", "--reviewed"]):
                self.assertEqual(phase.main(), 0)
                self.assertEqual(phase.main(), 0)
            fetch.assert_called_once()
            manifest = pd.read_csv(phase.ROOT / "configs/datasets.csv")
            self.assertEqual(len(manifest), 1)
            split = phase.ROOT / "data/splits/61.csv"
            folds = pd.read_csv(split)
            self.assertEqual(folds.validation_fold.value_counts().tolist(), [50] * 3)
            folds.loc[0, "row_id"] = 1
            folds.to_csv(split, index=False)
            with self.assertRaisesRegex(ValueError, "Row IDs"):
                phase.prepare_dataset(61, manifest.iloc[0])

    def test_numeric_category_retry(self):
        error = TypeError("expected string or bytes-like object, got 'int'")
        with tempfile.TemporaryDirectory() as folder, patch.object(
            phase, "ROOT", Path(folder)
        ), patch("sklearn.datasets.fetch_openml", side_effect=[error, self.source]) as fetch:
            result = phase.prepare_dataset(61, {}, reviewed=True)
            self.assertEqual(result["status"], "eligible")
            self.assertEqual(fetch.call_args.kwargs["parser"], "liac-arff")
            self.assertEqual(fetch.call_args.kwargs["data_id"], 61)

    def test_invalid_targets(self):
        for labels in [["a"] * 6, ["a"] * 4 + ["b"] * 2, ["a", None], [1.5, 2.5]]:
            y = pd.Series(labels, name="label")
            self.assertTrue(phase.validate_dataset(self.source.data.iloc[:len(y)], y))


if __name__ == "__main__":
    unittest.main()
