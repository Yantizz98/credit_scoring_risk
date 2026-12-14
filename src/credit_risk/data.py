"""Чтение исходного CSV и наполнение слоёв PostgreSQL."""

from pathlib import Path

import pandas as pd


# Поля в датасете Kaggle сохраняем явно: неожиданная колонка не попадёт в модель.
SOURCE_TO_DB = {
    "SeriousDlqin2yrs": "target",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}
RAW_COLUMNS = ["source_row_id", *SOURCE_TO_DB.values()]
NUMERIC_COLUMNS = [name for name in SOURCE_TO_DB.values() if name != "target"]


def read_source(csv_path: Path) -> pd.DataFrame:
    """Проверить структуру данных и сохранить значения до преобразования типов."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Не найден обучающий CSV: {csv_path}")
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(SOURCE_TO_DB) - set(df.columns)
    if missing:
        raise ValueError(f"Нет обязательных столбцов: {', '.join(sorted(missing))}")

    # В оригинальном cs-training.csv первый безымянный столбец — номер строки.
    index_name = "Unnamed: 0" if "Unnamed: 0" in df.columns else None
    source_id = df[index_name].str.strip() if index_name else pd.Series(
        range(1, len(df) + 1), index=df.index, dtype="int64"
    ).astype(str)
    df = df.rename(columns=SOURCE_TO_DB)[list(SOURCE_TO_DB.values())].copy()
    for column in df:
        df[column] = df[column].str.strip().replace("NA", "")
    df.insert(0, "source_row_id", source_id)

    ids = pd.to_numeric(df["source_row_id"], errors="coerce")
    if ids.isna().any() or ids.duplicated().any() or not (ids > 0).all() or not (ids.mod(1) == 0).all():
        raise ValueError("Номера строк должны быть уникальными положительными числами")
    df["source_row_id"] = ids.astype("int64")
    if df.empty or not df["target"].isin(["0", "1"]).all():
        raise ValueError("Нужен непустой обучающий CSV с метками target 0 и 1")

    for column in NUMERIC_COLUMNS:
        invalid = df[column].ne("") & pd.to_numeric(df[column], errors="coerce").isna()
        if invalid.any():
            raise ValueError(f"Неожиданные значения в {column}: {int(invalid.sum())} строк")
    return df


def populate_database(df: pd.DataFrame, dsn: str, project_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить raw и построить cleaned/features в одной транзакции."""
    import psycopg

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute((project_dir / "sql/01_schema.sql").read_text(encoding="utf-8"))
            # Таблицы создаются только для этого проекта; повторный запуск заменяет их содержимое.
            cur.execute("TRUNCATE TABLE features.credit_applications, cleaned.credit_applications, raw.credit_applications")
            columns = ", ".join(RAW_COLUMNS)
            with cur.copy(f"COPY raw.credit_applications ({columns}) FROM STDIN") as copy:
                for row in df[RAW_COLUMNS].itertuples(index=False, name=None):
                    copy.write_row(row)
            cur.execute((project_dir / "sql/02_layers.sql").read_text(encoding="utf-8"))

            cur.execute("SELECT COUNT(*) FROM cleaned.credit_applications")
            if cur.fetchone()[0] != len(df):
                raise RuntimeError("После очистки потерялись строки: проверьте SQL и исходный CSV")
            cur.execute("SELECT COUNT(*) FROM features.credit_applications")
            if cur.fetchone()[0] != len(df):
                raise RuntimeError("Слой features содержит неожиданное число строк")

            cur.execute("SELECT * FROM cleaned.credit_applications ORDER BY source_row_id")
            cleaned_columns = [column.name for column in cur.description]
            cleaned = pd.DataFrame(cur.fetchall(), columns=cleaned_columns)
            cur.execute("SELECT * FROM features.credit_applications ORDER BY source_row_id")
            feature_columns = [column.name for column in cur.description]
            features = pd.DataFrame(cur.fetchall(), columns=feature_columns)
    return cleaned, features


def export_model_input(features: pd.DataFrame, output_path: Path) -> None:
    """Сохранить ID для сверки аудита; обучение отбирает только список FEATURES."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    excluded = {"source_row_id", "age_for_audit"}
    columns = ["source_row_id", "target", *(c for c in features.columns if c not in excluded | {"target"})]
    features[columns].to_csv(output_path, index=False)


def export_audit_input(features: pd.DataFrame, output_path: Path) -> None:
    """Сохранить возраст отдельно от признаков для проверки на отложенной выборке."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features[["source_row_id", "target", "age_for_audit"]].to_csv(output_path, index=False)
