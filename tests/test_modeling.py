"""Сквозная проверка обучения на синтетической таблице, не являющейся отчётом по Kaggle."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_risk.modeling import FEATURES, load_model_data, train  # noqa: E402


class TestTraining(unittest.TestCase):
    def test_training_writes_metrics_and_does_not_use_audit_age_as_feature(self):
        rng = np.random.default_rng(42)
        rows = 160
        data = pd.DataFrame(rng.integers(0, 4, size=(rows, len(FEATURES))), columns=FEATURES)
        data["late_90"] = rng.binomial(1, .32, rows)
        data["target"] = ((data["late_90"] == 1) | (rng.random(rows) < .07)).astype(int)
        data["source_row_id"] = np.arange(1, rows + 1)
        audit = pd.DataFrame({"source_row_id": data["source_row_id"], "target": data["target"],
                              "age_for_audit": rng.integers(20, 70, rows)})
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            folder = Path(temp)
            data.to_csv(folder / "model_input.csv", index=False)
            audit.to_csv(folder / "audit_input.csv", index=False)
            x, _ = load_model_data(folder / "model_input.csv")
            self.assertEqual(x.columns.tolist(), FEATURES)
            result = train(folder / "model_input.csv", folder / "artifacts", folder / "reports",
                           folder / "audit_input.csv")
            self.assertTrue((folder / "artifacts/model.joblib").is_file())
            self.assertTrue((folder / "reports/cv_search.csv").is_file())
            self.assertTrue((folder / "reports/test_age_groups.csv").is_file())
            self.assertEqual(len(pd.read_csv(folder / "reports/test_metrics.csv")), 5)
            self.assertIn(result["model"], {"Logistic regression", "Decision tree", "Random forest", "Gradient boosting"})


if __name__ == "__main__":
    unittest.main()
