"""Промежуточная работа №4: логистическая регрессия в отдельном контейнере."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/model_input.csv"
OUT = ROOT / "out"


def main() -> None:
    if not DATA.is_file():
        raise FileNotFoundError(f"Не найден {DATA}. Скопируйте подготовленный CSV в data/.")
    frame = pd.read_csv(DATA)
    if "target" not in frame or frame.empty:
        raise ValueError("В CSV нужна непустая таблица с колонкой target")
    features = frame.drop(columns=["target", "source_row_id", "age_for_audit"], errors="ignore")
    if features.empty or len(features.select_dtypes(exclude="number").columns):
        raise ValueError("Ожидаются числовые признаки и бинарная целевая колонка target")
    target = frame["target"]
    if target.isna().any() or not target.isin([0, 1]).all() or target.nunique() != 2 or target.value_counts().min() < 5:
        raise ValueError("Цель должна содержать 0 и 1, не менее пяти строк каждого класса")

    # Медианы признаков вычисляются только по обучающей части.
    x_train, x_test, y_train, y_test = train_test_split(
        features, target.astype(int), test_size=0.2, stratify=target, random_state=42,
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, random_state=42))
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_test, predicted, zero_division=0),
        "rows_train": len(x_train), "rows_test": len(x_test),
        "features": features.columns.tolist(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("accuracy", "precision", "recall", "f1"):
        print(f"{key}: {metrics[key]:.4f}")
    print("confusion matrix:")
    print(metrics["confusion_matrix"])
    print("classification report:")
    print(metrics["classification_report"])
    print(f"Сохранены {OUT / 'model.joblib'} и {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
