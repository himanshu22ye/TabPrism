import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.datasets import load_iris

import data_preparation


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.source = load_iris(as_frame=True)
        self.source.target = self.source.target.astype("category")
        self.source.details = {"name": "iris", "version": "local-test"}

    def test_cache_and_splits(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            data_preparation, "ROOT", Path(folder)
        ), patch("sklearn.datasets.fetch_openml", return_value=self.source) as fetch:
            with patch("sys.argv", ["data_preparation.py", "61", "--reviewed"]):
                self.assertEqual(data_preparation.main(), 0)
                self.assertEqual(data_preparation.main(), 0)
            fetch.assert_called_once()
            manifest = pd.read_csv(data_preparation.ROOT / "configs/datasets.csv")
            self.assertEqual(len(manifest), 1)
            fold_file = data_preparation.ROOT / "data/splits/61.csv"
            folds = pd.read_csv(fold_file)
            self.assertEqual(folds.validation_fold.value_counts().tolist(), [50] * 3)
            folds.loc[0, "row_id"] = 1
            folds.to_csv(fold_file, index=False)
            with self.assertRaisesRegex(ValueError, "Row IDs"):
                data_preparation.prepare_dataset(61, manifest.iloc[0])

    def test_numeric_category_retry(self):
        error = TypeError("expected string or bytes-like object, got 'int'")
        with tempfile.TemporaryDirectory() as folder, patch.object(
            data_preparation, "ROOT", Path(folder)
        ), patch("sklearn.datasets.fetch_openml", side_effect=[error, self.source]) as fetch:
            result = data_preparation.prepare_dataset(61, {}, reviewed=True)
            self.assertEqual(result["status"], "eligible")
            self.assertEqual(fetch.call_args.kwargs["parser"], "liac-arff")
            self.assertEqual(fetch.call_args.kwargs["data_id"], 61)

    def test_monks_subset(self):
        # Use the real local pilot when available. The cache is excluded from Git.
        path = data_preparation.ROOT / "data/prepared/334.parquet"
        if not path.exists():
            self.skipTest("MONK's pilot is not cached")
        dataset = pd.read_parquet(path).drop(columns="row_id")
        self.assertEqual(len(dataset), 432)
        self.assertFalse(dataset.drop(columns="class").duplicated().any())
        repeated = pd.concat([dataset, dataset.iloc[:169]], ignore_index=True)
        self.source.data = repeated.drop(columns="class")
        self.source.target = repeated["class"]
        self.source.details = {"name": "monks-problems-2", "version": "1"}
        with tempfile.TemporaryDirectory() as folder, patch.object(
            data_preparation, "ROOT", Path(folder)
        ), patch("sklearn.datasets.fetch_openml", return_value=self.source):
            record = data_preparation.prepare_dataset(334, {})
            result = pd.read_parquet(Path(folder) / "data/prepared/334.parquet")
            pd.testing.assert_frame_equal(result.drop(columns="row_id"), dataset)
            self.assertEqual(record["fold_sizes"], "[144, 144, 144]")

    def test_invalid_targets(self):
        for labels in [["a"] * 6, ["a"] * 4 + ["b"] * 2, ["a", None], [1.5, 2.5]]:
            target = pd.Series(labels, name="label")
            self.assertTrue(data_preparation.validate_dataset(self.source.data.iloc[:len(target)], target))


if __name__ == "__main__":
    unittest.main()
