"""Проверить наличие и согласованность файлов после полного запуска проекта."""

import json
import os
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from pptx import Presentation


ROOT = Path(__file__).resolve().parents[1]
needed = [
    "data/raw/cs-training.csv", "data/processed/model_input.csv", "data/processed/audit_input.csv",
    "reports/eda/summary.md", "reports/model/test_metrics.csv", "reports/model/cv_search.csv",
    "reports/model/test_age_groups.csv", "reports/model/summary.md", "artifacts/model.joblib",
    "artifacts/model_metadata.json", "docs/report.pdf", "docs/presentation.pptx",
]
missing = [name for name in needed if not (ROOT / name).is_file()]
if missing:
    raise SystemExit("Недостающие файлы после запуска:\n" + "\n".join(missing))

model = pd.read_csv(ROOT / "data/processed/model_input.csv")
audit = pd.read_csv(ROOT / "data/processed/audit_input.csv")
meta = json.loads((ROOT / "artifacts/model_metadata.json").read_text(encoding="utf-8"))
metrics = pd.read_csv(ROOT / "reports/model/test_metrics.csv")
assert len(model) == len(audit) == sum(meta["rows"].values()), "Число строк в выгрузках и модели различается"
assert model["source_row_id"].equals(audit["source_row_id"]), "Строки аудита не совпадают"
assert "age_for_audit" not in meta["feature_columns"], "Возраст попал в признаки модели"
assert len(metrics) == 5, "Ожидается константная модель и четыре алгоритма"
assert all(name in metrics.columns for name in ("accuracy", "precision", "recall", "f1", "roc_auc"))
pages = len(PdfReader(ROOT / "docs/report.pdf").pages)
slides = len(Presentation(ROOT / "docs/presentation.pptx").slides)
assert 5 <= pages <= 15 and 10 <= slides <= 15, "Нарушен объём отчёта или презентации"
print(f"Файлы согласованы: {len(model)} строк; PDF {pages} страниц; презентация {slides} слайдов")
print(f"Итоговая модель: {meta['model']}; ROC-AUC на test: {meta['operating_point_test']['roc_auc']:.4f}")
print("Критерий задания ROC-AUC >= 0.75:", "достигнут" if meta["operating_point_test"]["roc_auc"] >= 0.75 else "не достигнут")
print("Локальная проверка инференса < 200 мс:", "достигнут" if meta["inference_ms_p95_local"] < 200 else "не достигнут")
if os.getenv("DATABASE_URL"):
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        with connection.cursor() as cursor:
            counts = []
            for layer in ("raw", "cleaned", "features"):
                cursor.execute(f"SELECT COUNT(*) FROM {layer}.credit_applications")
                counts.append(cursor.fetchone()[0])
    assert counts == [len(model)] * 3, f"Число строк в слоях PostgreSQL различается: {counts}"
    print("Число строк по слоям PostgreSQL совпадает:", counts)
else:
    print("Проверка PostgreSQL пропущена: не задана переменная DATABASE_URL")
