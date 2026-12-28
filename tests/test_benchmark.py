import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from benchmark import UnsupportedInput, completed, evaluate, preprocessing, save


class BenchmarkTests(unittest.TestCase):
    @patch.dict("sys.modules", torch=unittest.mock.MagicMock())
    @patch("benchmark.classifier")
    def test_gpu_timing_and_limits(self, classifier):
        import torch

        features = pd.DataFrame({"x": [1, 2, 3, 4]})
        target = pd.Series(["a", "b", "a", "b"])
        validation = features["x"] > 2
        classifier.return_value.predict.return_value = pd.Series([0, 1]).to_numpy()
        with patch.object(torch.cuda, "synchronize") as synchronize:
            result = evaluate("tabpfn", features, target, validation)
            self.assertEqual(synchronize.call_count, 3)
        self.assertEqual(result["score"], 1)
        wide = pd.DataFrame(1, index=features.index, columns=range(501))
        with self.assertRaises(UnsupportedInput):
            evaluate("tabpfn", wide, target, validation)
        classifier.return_value.fit.assert_called_once()

    def test_resume_checks_identity_and_metrics(self):
        key = dict(dataset_id=31, checksum="abc", model="forest", fold=0, config_id="v1")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text("{")
            self.assertFalse(completed(path, key))
            result = dict(key, status="success", score=0.8, fit_s=1, predict_s=0.1, error="")
            save(path, result)
            self.assertTrue(completed(path, key))
            self.assertTrue(completed(path, key, retry_failed=True))
            self.assertFalse(completed(path, dict(key, checksum="def")))
            self.assertFalse(completed(path, dict(key, config_id="v2")))
            save(path, dict(result, score=1.1))
            self.assertFalse(completed(path, key))
            save(path, dict(key, status="failed", error="fit failed"))
            self.assertTrue(completed(path, key))
            self.assertFalse(completed(path, key, retry_failed=True))

    def test_training_statistics_and_unknown_category(self):
        train = pd.DataFrame({"x": [1, 3, None], "group": ["a", "b", "a"]})
        test = pd.DataFrame({"x": [None, 100], "group": ["new", "b"]})
        transform = preprocessing(train, "logistic").fit(train)
        values = transform.transform(test)
        self.assertEqual(values[0].tolist(), [0, 0, 0])
        self.assertGreater(values[1, 0], 100)
