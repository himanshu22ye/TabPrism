import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app
from cli import recommend_csv

CSV = b"x,color,label\n1,a,0\n2,b,1\n3,a,0\n4,b,1\n5,b,1\n6,a,0\n"


class DemoTests(unittest.TestCase):
    def test_health(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})

    def test_invalid_input(self):
        for content in [b"", b"\xff", b"x,label,label\n", b"x,label\n1,2,3\n",
                        CSV.replace(b"1,a,0", b"1,a, "), CSV.replace(b",1\n", b",0\n"),
                        CSV.replace(b"1,a,0", b"inf,a,0"), CSV.replace(b"label", b"bad"),
                        b"label\na\na\na\nb\nb\nb\n", b"x,label\n1,a\n2,b\n"]:
            with self.subTest(content=content), self.assertRaises(ValueError):
                recommend_csv(io.BytesIO(content), "label", 1)
        for budget in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                recommend_csv(io.BytesIO(CSV), "label", budget)

    def test_abstention(self):
        result = recommend_csv(io.BytesIO(CSV), "label", 1e-10)
        self.assertEqual(result["choices"], [])
        self.assertIn("overhead", result["reason"])

    @patch("benchmark.classifier", side_effect=AssertionError("Unexpected training"))
    def test_api(self, classifier):
        with TestClient(app) as client:
            def request(target="label", budget="6", gpu="false"):
                return client.post("/recommend", files={"file": ("demo.csv", CSV, "text/csv")},
                                   data=dict(target=target, budget=budget, gpu=gpu))

            response = request()
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["profile"], dict(
                rows=6, features=2, classes=2, missing_share=0, categorical_share=0.5,
                cardinality_mean=4, cardinality_median=4, cardinality_max=6, minority_share=0.5,
            ))
            choices = result["choices"]
            self.assertEqual([p["rank"] for p in choices], [1, 2, 3])
            scores = [p["estimated_balanced_accuracy"] for p in choices]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for choice in choices:
                self.assertEqual(choice["device"], "cpu")
                self.assertLessEqual(choice["estimated_fold_s"] + result["overhead_s"], 6)
            self.assertEqual(request("unknown").status_code, 422)
            self.assertEqual(request(budget="0").status_code, 422)
            self.assertEqual(request(gpu="invalid").status_code, 422)
            abstained = request(budget="1e-10").json()
            self.assertEqual(abstained["choices"], [])
            self.assertEqual(abstained["profile"], result["profile"])
            classifier.assert_not_called()
