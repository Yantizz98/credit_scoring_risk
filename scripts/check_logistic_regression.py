"""Отдельная проверка чувствительности логистической регрессии к аномальным кодам.

Основная модель, её порог и опубликованные результаты не изменяются.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_risk.modeling import FEATURES, load_model_data  # noqa: E402


def transform_fixed(x: pd.DataFrame) -> pd.DataFrame:
    """Применить заранее заданные преобразования без оценки параметров по выборке."""
    transformed = x.copy()
    overdue = ["late_30_59", "late_60_89", "late_90"]
    transformed["anomalous_late_code"] = transformed[overdue].isin([96, 98]).any(axis=1).astype(int)
    transformed[overdue] = transformed[overdue].mask(transformed[overdue].isin([96, 98]))
    transformed["total_late_payments"] = transformed[overdue].fillna(0).sum(axis=1)
    for column in [*overdue, "total_late_payments"]:
        transformed[column] = transformed[column].clip(upper=20)
    for column in ["revolving_utilization", "debt_ratio", "monthly_income"]:
        transformed[column] = np.log1p(transformed[column].clip(lower=0))
    return transformed


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка логистической регрессии на том же разделении")
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/model_input.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/model/logistic_sensitivity.csv")
    args = parser.parse_args()
    x, y = load_model_data(args.input)
    train_idx, holdout_idx = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=42,
    )
    validation_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.5, stratify=y.iloc[holdout_idx], random_state=42,
    )
    # Коды 96/98 считаются значениями с невыясненным происхождением: сохраняем флаг.
    # Медианы и параметры масштаба обучаются только на train внутри конвейера.
    transformed = transform_fixed(x)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1500, random_state=42),
    )
    model.fit(transformed.iloc[train_idx], y.iloc[train_idx])
    result = []
    for part, idx in [("validation", validation_idx), ("test", test_idx)]:
        score = model.predict_proba(transformed.iloc[idx])[:, 1]
        result.append({
            "part": part, "rows": len(idx),
            "roc_auc": roc_auc_score(y.iloc[idx], score),
            "pr_auc": average_precision_score(y.iloc[idx], score),
            "iterations": int(model[-1].n_iter_[0]),
            "converged": bool(model[-1].n_iter_[0] < model[-1].max_iter),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_csv(args.output, index=False)
    print(pd.DataFrame(result).to_string(index=False))
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
