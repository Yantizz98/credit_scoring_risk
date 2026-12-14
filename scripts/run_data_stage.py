"""Загрузить cs-training.csv, построить слои БД и подготовить EDA."""

import argparse
import os
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from credit_risk.data import export_audit_input, export_model_input, populate_database, read_source  # noqa: E402
from credit_risk.eda import build_eda  # noqa: E402
from download_data import download_training_csv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка кредитных данных в PostgreSQL и анализ")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "data/raw/cs-training.csv")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    args = parser.parse_args()
    if not args.database_url:
        parser.error("Укажите --database-url либо переменную DATABASE_URL (пример в .env.example)")

    input_path = args.input
    if input_path == PROJECT_DIR / "data/raw/cs-training.csv" and not input_path.is_file():
        input_path = download_training_csv()

    source = read_source(input_path)
    print(f"CSV: {len(source)} строк; метки: {source['target'].value_counts().to_dict()}")
    cleaned, features = populate_database(source, args.database_url, PROJECT_DIR)
    print(f"PostgreSQL: raw={len(source)}, cleaned={len(cleaned)}, features={len(features)}")
    export_model_input(features, PROJECT_DIR / "data/processed/model_input.csv")
    export_audit_input(features, PROJECT_DIR / "data/processed/audit_input.csv")
    build_eda(cleaned, PROJECT_DIR / "reports/eda")
    print("Подготовлены data/processed/model_input.csv, audit_input.csv и reports/eda/")


if __name__ == "__main__":
    main()

