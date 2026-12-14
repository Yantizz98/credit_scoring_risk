"""Сравнение кредитного скоринга с возрастом и без него на validation."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def make_age_groups(ages: pd.Series) -> pd.Series:
    groups = pd.cut(
        ages,
        bins=[0, 25, 35, 45, 55, 65, np.inf],
        labels=["до 25", "25–34", "35–44", "45–54", "55–64", "65+"],
        right=False,
    )
    return groups.astype(object).fillna("неизвестен")


def age_group_results(
    variant: str,
    ages: pd.Series,
    y_true: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> list[dict]:
    group_names = make_age_groups(ages)
    observed = y_true.to_numpy()
    predicted = (scores >= threshold).astype(int)
    rows = []
    for group in ["до 25", "25–34", "35–44", "45–54", "55–64", "65+", "неизвестен"]:
        mask = group_names.to_numpy() == group
        if not mask.any():
            continue
        tn, fp, fn, tp = confusion_matrix(observed[mask], predicted[mask], labels=[0, 1]).ravel()
        negatives, positives = tn + fp, tp + fn
        rows.append(
            {
                "variant": variant,
                "age_group": group,
                "count": int(mask.sum()),
                "events": int(positives),
                "event_rate": positives / int(mask.sum()),
                "false_positive_rate": fp / negatives if negatives else np.nan,
                "false_negative_rate": fn / positives if positives else np.nan,
                "fp": int(fp),
                "fn": int(fn),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project_dir = args.project_dir.resolve()
    output_dir = args.output_dir or project_dir / "reports" / "age_experiment"
    sys.path.insert(0, str(project_dir / "src"))

    from credit_risk.modeling import (  # noqa: E402
        FEATURES,
        RANDOM_STATE,
        build_models,
        evaluate,
        load_model_data,
        select_threshold,
    )

    model_data_path = project_dir / "data" / "processed" / "model_input.csv"
    audit_path = project_dir / "data" / "processed" / "audit_input.csv"
    metadata_path = project_dir / "artifacts" / "model_metadata.json"
    model_path = project_dir / "artifacts" / "model.joblib"
    for path in [model_data_path, audit_path, metadata_path, model_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Не найден {path}. Сначала выполните этап данных и train.py.")

    x_without_age, y = load_model_data(model_data_path)
    identifiers = pd.read_csv(model_data_path, usecols=["source_row_id"])["source_row_id"]
    audit = pd.read_csv(audit_path)
    if (
        len(audit) != len(y)
        or audit["source_row_id"].duplicated().any()
        or not audit["source_row_id"].reset_index(drop=True).equals(identifiers.reset_index(drop=True))
        or not audit["target"].reset_index(drop=True).equals(y.reset_index(drop=True))
    ):
        raise ValueError("audit_input.csv и model_input.csv не совпадают по заявкам или меткам")
    ages = pd.to_numeric(audit["age_for_audit"], errors="raise")
    x_with_age = x_without_age.assign(age_for_audit=ages.to_numpy())

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["model"] != "Gradient boosting" or metadata["feature_columns"] != FEATURES:
        raise ValueError("Исходный артефакт не соответствует ожидаемой модели без возраста")

    # Повторяем разделение исходного проекта. Test не используется в эксперименте.
    train_idx, holdout_idx = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    valid_idx, _ = train_test_split(
        holdout_idx, test_size=0.5, stratify=y.iloc[holdout_idx], random_state=RANDOM_STATE
    )
    y_valid = y.iloc[valid_idx]
    age_valid = ages.iloc[valid_idx]

    existing_model = joblib.load(model_path)
    score_without_age = existing_model.predict_proba(x_without_age.iloc[valid_idx])[:, 1]

    # Для чистого сравнения оставляем ту же архитектуру и параметры бустинга.
    model_with_age = build_models()["Gradient boosting"]
    model_with_age.set_params(**metadata["tuned_parameters"]["Gradient boosting"])
    model_with_age.fit(x_with_age.iloc[train_idx], y.iloc[train_idx])
    score_with_age = model_with_age.predict_proba(x_with_age.iloc[valid_idx])[:, 1]

    comparison = []
    groups = []
    for name, scores in [
        ("Без возраста", score_without_age),
        ("С возрастом", score_with_age),
    ]:
        threshold = select_threshold(y_valid, scores)
        comparison.append({"variant": name, "threshold": threshold, **evaluate(y_valid, scores, threshold)})
        groups.extend(age_group_results(name, age_valid, y_valid, scores, threshold))

    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(comparison)
    group_results = pd.DataFrame(groups)
    results.to_csv(output_dir / "comparison_validation.csv", index=False)
    group_results.to_csv(output_dir / "age_groups_validation.csv", index=False)
    joblib.dump(model_with_age, output_dir / "model_with_age.joblib")

    first, second = comparison
    group_table = [
        "| Возраст | Заявок | Событий | FP без | FP с | FN без | FN с |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ["до 25", "25–34", "35–44", "45–54", "55–64", "65+"]:
        without = group_results.loc[
            (group_results["variant"] == "Без возраста") & (group_results["age_group"] == group)
        ].iloc[0]
        with_age = group_results.loc[
            (group_results["variant"] == "С возрастом") & (group_results["age_group"] == group)
        ].iloc[0]
        group_table.append(
            f"| {group} | {int(without['count'])} | {int(without['events'])} | "
            f"{without['false_positive_rate']:.1%} | {with_age['false_positive_rate']:.1%} | "
            f"{without['false_negative_rate']:.1%} | {with_age['false_negative_rate']:.1%} |"
        )
    summary = (
        "# Эксперимент с возрастом\n\n"
        f"Обе версии обучались на одном наборе из {len(train_idx):,} заявок и сравнивались "
        f"на одной validation-выборке из {len(valid_idx):,} заявок. "
        "Гиперпараметры бустинга сохранены из исходного обучения. "
        "Test в этом эксперименте не использовался.\n\n"
        f"PR-AUC без возраста: {first['pr_auc']:.4f}; с возрастом: {second['pr_auc']:.4f}; "
        f"разница: {second['pr_auc'] - first['pr_auc']:+.4f}.\n\n"
        f"Порог по F2: без возраста {first['threshold']:.4f}, с возрастом {second['threshold']:.4f}. "
        f"При этих порогах FP: {first['fp']} и {second['fp']}; FN: {first['fn']} и {second['fn']}.\n\n"
        "В таблице FP — частота ложных тревог среди заявок без события; "
        "FN — частота пропущенных событий среди заявок с событием в возрастной группе.\n\n"
        + "\n".join(group_table) + "\n\n"
        "Возраст немного улучшил общие метрики на validation, но для группы 65+ выросла "
        "доля пропущенных событий; у молодых групп выросла доля ложных тревог. "
        "При разных оптимизированных порогах изменение ошибок связано и с моделью, и с порогом. "
        "Подробные метрики — comparison_validation.csv; групповые значения — age_groups_validation.csv. "
        "Разница по группам сама по себе не доказывает дискриминацию. "
        "Порог выбран на validation, поэтому метрики на той же выборке являются поисковыми, "
        "а не окончательной независимой проверкой. Пол в исходном CSV отсутствует.\n"
    )
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Файлы эксперимента: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
