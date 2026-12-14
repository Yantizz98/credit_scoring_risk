"""Проверки чтения исходного файла и разделения входа модели и аудита."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_risk.data import SOURCE_TO_DB, export_audit_input, export_model_input, read_source  # noqa: E402


class TestInput(unittest.TestCase):
    def test_bad_labels_or_repeated_ids_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "source.csv"
            row = {name: "0" for name in SOURCE_TO_DB}
            row["age"] = "42"
            invalid = pd.DataFrame([{"Unnamed: 0": "1", **row}, {"Unnamed: 0": "1", **row}])
            invalid.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_source(path)
            invalid.loc[1, "Unnamed: 0"] = "2"
            invalid.loc[1, "SeriousDlqin2yrs"] = "9"
            invalid.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_source(path)

    def test_age_stays_in_audit_and_id_is_excluded_from_training(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            folder = Path(temp)
            frame = pd.DataFrame([{
                "source_row_id": 1, "target": 1, "age_for_audit": 55,
                "monthly_income": None, "monthly_income_missing": 1,
            }])
            export_model_input(frame, folder / "model_input.csv")
            export_audit_input(frame, folder / "audit_input.csv")
            model = pd.read_csv(folder / "model_input.csv")
            audit = pd.read_csv(folder / "audit_input.csv")
            self.assertNotIn("age_for_audit", model.columns)
            self.assertEqual(model["source_row_id"].tolist(), audit["source_row_id"].tolist())
            self.assertEqual(audit["age_for_audit"].tolist(), [55])


if __name__ == "__main__":
    unittest.main()
