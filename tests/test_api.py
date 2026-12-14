"""Проверка валидации REST API и контракта ответа без обученного артефакта."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api  # noqa: E402


class FakeModel:
    def predict_proba(self, frame):
        assert frame["total_late_payments"].iloc[0] == 2
        assert frame["monthly_income_missing"].iloc[0] == 1
        return np.array([[0.3, 0.7]])


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.application = {
            "revolving_utilization": .4, "late_30_59": 1, "debt_ratio": .5,
            "open_credit_lines": 3, "late_90": 1, "real_estate_loans": 0,
            "late_60_89": 0, "dependents": 1,
        }

    def test_invalid_negative_value_is_rejected(self):
        self.application["late_90"] = -1
        self.assertEqual(self.client.post("/predict", json=self.application).status_code, 422)

    def test_response_contains_score_and_control_decision(self):
        with patch.object(api, "load_artifact", return_value=(FakeModel(),
                         {"threshold": .4, "model": "Test", "feature_columns": api.FEATURES})):
            response = self.client.post("/predict", json=self.application)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["score"], .7)
        self.assertTrue(response.json()["review_required"])


if __name__ == "__main__":
    unittest.main()
