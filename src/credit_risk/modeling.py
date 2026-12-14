"""Сравнение моделей просрочки и контроль ошибок на отложенной выборке."""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


RANDOM_STATE = 42
FEATURES = [
    "revolving_utilization", "late_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "late_90", "real_estate_loans", "late_60_89",
    "dependents", "total_late_payments", "monthly_income_missing", "dependents_missing",
]


def load_model_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Проверить структуру выгрузки до обучения и убрать технические колонки."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найдена выгрузка: {path}. Сначала выполните scripts/run_data_stage.py")
    data = pd.read_csv(path)
    required = {"target", *FEATURES}
    if data.empty or not required.issubset(data.columns):
        raise ValueError(f"Отсутствуют колонки: {sorted(required - set(data.columns))}; строк: {len(data)}")
    if data.columns.duplicated().any():
        raise ValueError("В CSV есть повторяющиеся имена колонок")
    if data["target"].isna().any() or not data["target"].isin([0, 1]).all():
        raise ValueError("Метка target должна содержать только 0 и 1")
    x = data[FEATURES].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    if x.isna().all().any():
        raise ValueError("Есть признак, полностью состоящий из пропусков")
    y = data["target"].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Для разделения на три части требуется как минимум 5 наблюдений каждого класса")
    return x, y


def build_models() -> dict:
    """Константный ориентир, базовая логистическая модель и три дополнительных алгоритма."""
    return {
        "Constant baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), RobustScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Decision tree": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=100, min_samples_leaf=10,
                                   n_jobs=-1, random_state=RANDOM_STATE),
        ),
        "Gradient boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=160, learning_rate=0.06,
                                           l2_regularization=1.0, random_state=RANDOM_STATE),
        ),
    }


def parameter_grids() -> dict:
    """Небольшие сетки для сравнения по кросс-валидации только на train."""
    return {
        "Logistic regression": {"logisticregression__C": [0.3, 1.0]},
        "Decision tree": {"decisiontreeclassifier__max_depth": [6, 10],
                          "decisiontreeclassifier__min_samples_leaf": [20]},
        "Random forest": {"randomforestclassifier__min_samples_leaf": [10, 25]},
        "Gradient boosting": {"histgradientboostingclassifier__max_leaf_nodes": [15, 31]},
    }


def evaluate(y: pd.Series, score: np.ndarray, threshold: float) -> dict:
    decision = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, decision)),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "precision": float(precision_score(y, decision, zero_division=0)),
        "recall": float(recall_score(y, decision, zero_division=0)),
        "f1": float(f1_score(y, decision, zero_division=0)),
        "f2": float(fbeta_score(y, decision, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, decision)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(y: pd.Series, score: np.ndarray) -> float:
    """Выбрать порог по F2 только на validation: полнота важнее точности."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    if not len(thresholds):
        return 0.5
    beta2 = 4
    f2 = (1 + beta2) * precision[:-1] * recall[:-1] / (
        beta2 * precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.argmax(f2))])


def age_audit(path: Path, y: pd.Series, score: np.ndarray, indices: np.ndarray,
              threshold: float, output_dir: Path) -> None:
    """Сравнить частоты событий и ошибки по возрасту на том же test-разделении."""
    if not path.is_file():
        return
    audit = pd.read_csv(path)
    if len(audit) != len(y) or not audit["target"].reset_index(drop=True).equals(y.reset_index(drop=True)):
        raise ValueError("audit_input.csv не соответствует model_input.csv: заново выполните этап данных")
    if audit["source_row_id"].duplicated().any():
        raise ValueError("В audit_input.csv повторяются source_row_id")
    selected = audit.iloc[indices].copy()
    selected["observed"] = y.iloc[indices].to_numpy()
    selected["predicted"] = (score >= threshold).astype(int)
    selected["age_group"] = pd.cut(
        selected["age_for_audit"], bins=[0, 25, 35, 45, 55, 65, np.inf],
        labels=["до 25", "25–34", "35–44", "45–54", "55–64", "65+"], right=False,
    ).astype(object).fillna("неизвестен")
    rows = []
    for group, part in selected.groupby("age_group", sort=True):
        tn, fp, fn, tp = confusion_matrix(part.observed, part.predicted, labels=[0, 1]).ravel()
        rows.append({
            "age_group": group, "count": len(part), "events": int(part.observed.sum()),
            "event_rate": float(part.observed.mean()),
            "recall": float(tp / (tp + fn)) if tp + fn else np.nan,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else np.nan,
        })
    pd.DataFrame(rows).to_csv(output_dir / "test_age_groups.csv", index=False)


def train(input_path: Path, output_dir: Path, report_dir: Path, audit_path: Path | None = None) -> dict:
    x, y = load_model_data(input_path)
    if audit_path is not None and audit_path.is_file():
        source_ids = pd.read_csv(input_path, usecols=["source_row_id"])["source_row_id"]
        audit = pd.read_csv(audit_path, usecols=["source_row_id", "target"])
        if (len(audit) != len(y) or audit["source_row_id"].duplicated().any()
                or not audit["target"].reset_index(drop=True).equals(y)
                or not audit["source_row_id"].reset_index(drop=True).equals(source_ids)):
            raise ValueError("audit_input.csv не соответствует model_input.csv: заново выполните этап данных")

    # Фиксируем разделение 60/20/20; тест не участвует в выборе модели и порога.
    train_idx, holdout_idx = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=RANDOM_STATE,
    )
    valid_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.5, stratify=y.iloc[holdout_idx], random_state=RANDOM_STATE,
    )
    x_train, x_valid, x_test = x.iloc[train_idx], x.iloc[valid_idx], x.iloc[test_idx]
    y_train, y_valid, y_test = y.iloc[train_idx], y.iloc[valid_idx], y.iloc[test_idx]
    if x_train.isna().all().any():
        raise ValueError("В train есть признак без значений: проверьте выгрузку и состав выборки")
    models = build_models()
    fitted = {}
    validation_scores = {}
    cv_results = []
    tuned_parameters = {}
    if len(x_train) > 30000:
        cv_idx, _ = train_test_split(
            np.arange(len(y_train)), train_size=30000, stratify=y_train, random_state=RANDOM_STATE,
        )
    else:
        cv_idx = np.arange(len(y_train))
    cv_folds = min(3, int(y_train.iloc[cv_idx].value_counts().min()))
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    for name, model in models.items():
        print(f"Обучение: {name}", flush=True)
        if name in parameter_grids():
            search = GridSearchCV(model, parameter_grids()[name], cv=folds,
                                  scoring="average_precision", n_jobs=1, refit=True)
            search.fit(x_train.iloc[cv_idx], y_train.iloc[cv_idx])
            tuned_parameters[name] = search.best_params_
            for candidate, mean, std in zip(search.cv_results_["params"],
                                            search.cv_results_["mean_test_score"],
                                            search.cv_results_["std_test_score"]):
                cv_results.append({"model": name, "parameters": str(candidate),
                                   "mean_pr_auc": float(mean), "std_pr_auc": float(std)})
            model = search.best_estimator_
        model.fit(x_train, y_train)
        fitted[name] = model
        validation_scores[name] = model.predict_proba(x_valid)[:, 1]

    # Модель сравниваем по PR-AUC на validation; тест оцениваем после выбора.
    candidates = [name for name in models if name != "Constant baseline"]
    winner = max(candidates, key=lambda name: average_precision_score(y_valid, validation_scores[name]))
    threshold = select_threshold(y_valid, validation_scores[winner])
    test_scores = {name: model.predict_proba(x_test)[:, 1] for name, model in fitted.items()}
    validation_rows = [{"model": name, "threshold": 0.5, **evaluate(y_valid, validation_scores[name], 0.5)}
                       for name in models]
    test_rows = [{"model": name, "threshold": 0.5, **evaluate(y_test, test_scores[name], 0.5)}
                 for name in models]
    operating = evaluate(y_test, test_scores[winner], threshold)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation_rows).to_csv(report_dir / "validation_metrics.csv", index=False)
    pd.DataFrame(test_rows).to_csv(report_dir / "test_metrics.csv", index=False)
    pd.DataFrame(cv_results).to_csv(report_dir / "cv_search.csv", index=False)
    pd.DataFrame([{"model": winner, "threshold": threshold, **operating}]).to_csv(
        report_dir / "operating_point.csv", index=False,
    )
    predictions = pd.DataFrame({"observed": y_test.to_numpy(), "score": test_scores[winner]})
    predictions.to_csv(report_dir / "test_predictions.csv", index=False)
    if audit_path is not None:
        age_audit(audit_path, y, test_scores[winner], test_idx, threshold, report_dir)

    # Храним модель и описание порога вместе: приложение воспроизводит тот же расчёт.
    sample_for_speed = x_test.iloc[[0]]
    for _ in range(3):
        fitted[winner].predict_proba(sample_for_speed)
    inference_ms = []
    for _ in range(30):
        started = time.perf_counter()
        fitted[winner].predict_proba(sample_for_speed)
        inference_ms.append((time.perf_counter() - started) * 1000)
    info = {
        "model": winner, "threshold": threshold, "feature_columns": FEATURES,
        "tuned_parameters": tuned_parameters, "cv_folds": cv_folds, "cv_subset_rows": len(cv_idx),
        "inference_ms_p95_local": float(np.percentile(inference_ms, 95)),
        "training_medians": {name: float(value) for name, value in x_train.median().items()},
        "random_state": RANDOM_STATE, "rows": {"train": len(train_idx), "validation": len(valid_idx), "test": len(test_idx)},
        "event_rate_test": float(y_test.mean()), "validation_pr_auc": float(average_precision_score(y_valid, validation_scores[winner])),
        "operating_point_test": operating, "sklearn_version": sklearn.__version__,
    }
    joblib.dump(fitted[winner], output_dir / "model.joblib")
    (output_dir / "model_metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # Перестановка признаков оценивается на validation и описывает модель в целом.
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(
        len(x_valid), size=min(1000, len(x_valid)), replace=False,
    )
    importance = permutation_importance(
        fitted[winner], x_valid.iloc[sample_idx], y_valid.iloc[sample_idx],
        scoring="average_precision", n_repeats=3, random_state=RANDOM_STATE,
    )
    pd.DataFrame({"feature": FEATURES, "importance_pr_auc": importance.importances_mean}).sort_values(
        "importance_pr_auc", ascending=False,
    ).to_csv(report_dir / "validation_feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in models:
        precision, recall, _ = precision_recall_curve(y_test, test_scores[name])
        ax.plot(recall, precision, label=name)
    ax.axhline(y_test.mean(), color="gray", linestyle="--", label="Доля событий")
    ax.set(xlabel="Recall (полнота)", ylabel="Precision (точность)", title="Precision–Recall на test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(report_dir / "precision_recall_test.png", dpi=140)
    plt.close(fig)

    summary = (
        "# Результат сравнения моделей\n\n"
        f"Данные: {len(y):,} заявок; train {len(train_idx):,}, validation {len(valid_idx):,}, test {len(test_idx):,}. "
        f"Доля события на test: {y_test.mean():.2%}.\n\n"
        f"По PR-AUC на validation выбрана модель {winner}; PR-AUC {info['validation_pr_auc']:.4f}. "
        f"Порог {threshold:.4f} выбран на validation по F2.\n\n"
        f"На test при выбранном пороге: PR-AUC {operating['pr_auc']:.4f}, "
        f"ROC-AUC {operating['roc_auc']:.4f}, accuracy {operating['accuracy']:.4f}, "
        f"precision {operating['precision']:.4f}, recall {operating['recall']:.4f}, "
        f"F1 {operating['f1']:.4f}; FP {operating['fp']}, FN {operating['fn']}. "
        "FP — заявки без события, помеченные как риск; FN — пропущенные события.\n\n"
        "Возраст не входил в признаки модели; отдельный файл test_age_groups.csv "
        "показывает групповой аудит ошибок при наличии audit_input.csv. Разница между группами "
        "не доказывает дискриминацию и требует проверки размера групп и иных факторов.\n\n"
        "Набор не содержит календарной даты заявки, EAD и LGD. Случайное разделение не проверяет "
        "устойчивость модели во времени; денежные потери и оптимальный бизнес-порог не рассчитаны. "
        "Скор модели не следует считать подтверждённой калиброванной PD без отдельной проверки.\n"
    )
    (report_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    return info
