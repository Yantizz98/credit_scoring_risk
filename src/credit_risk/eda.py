"""EDA кредитных данных: таблицы, графики и выводы на основе расчётов."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def build_eda(cleaned: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = cleaned.copy()
    numeric = [column for column in data.select_dtypes(include="number") if column != "source_row_id"]
    n = len(data)
    if n == 0 or "target" not in data:
        raise ValueError("Для EDA нужны строки и целевой столбец target")

    # Статистика качества и распределение риска по классам.
    class_counts = data["target"].value_counts().reindex([0, 1], fill_value=0)
    balance = pd.DataFrame({"target": class_counts.index, "count": class_counts.values})
    balance["share_percent"] = (balance["count"] / n * 100).round(2)
    balance.to_csv(output_dir / "class_balance.csv", index=False)
    missing = data.isna().sum().sort_values(ascending=False)
    missing_table = pd.DataFrame({"column": missing.index, "missing_count": missing.values})
    missing_table["missing_percent"] = (missing_table["missing_count"] / n * 100).round(2)
    missing_table.to_csv(output_dir / "missingness.csv", index=False)
    data[numeric].describe(percentiles=[.5, .9, .95, .99]).T.to_csv(output_dir / "numeric_summary.csv")
    # Совпадения по признакам считаем, но не удаляем: разные клиенты могут иметь одинаковые показатели.
    repeated = int(data.duplicated(subset=[column for column in data if column != "source_row_id"]).sum())
    pd.DataFrame([{"repeated_feature_rows": repeated, "total_rows": n}]).to_csv(
        output_dir / "duplicate_profiles.csv", index=False,
    )

    # IQR показывает возможные выбросы; строки автоматически не удаляем.
    outliers = []
    for column in numeric:
        if column == "target":
            continue
        values = data[column].dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        outliers.append({"column": column, "iqr_outliers": count,
                         "share_of_nonmissing_percent": round(count / len(values) * 100, 2)})
    pd.DataFrame(outliers).to_csv(output_dir / "outliers_iqr.csv", index=False)

    correlations = data[numeric].corr(method="spearman")
    correlations.to_csv(output_dir / "spearman_correlations.csv")
    # Возраст используется только для описательного аудита групп.
    age_groups = pd.cut(
        data["age"], bins=[0, 25, 35, 45, 55, 65, float("inf")],
        labels=["до 25", "25–34", "35–44", "45–54", "55–64", "65+"],
        right=False,
    )
    age_audit = data.assign(age_group=age_groups).groupby("age_group", observed=True)["target"].agg(
        count="size", events="sum", event_rate="mean"
    ).reset_index()
    age_audit["event_rate_percent"] = (age_audit.pop("event_rate") * 100).round(2)
    age_audit.to_csv(output_dir / "age_groups.csv", index=False)
    # Групповые частоты для трёх проверяемых гипотез; они описывают ассоциации.
    data.assign(late_history=(data[["late_30_59", "late_60_89", "late_90"]]
                              .fillna(0).sum(axis=1) > 0).astype(int)).groupby("late_history")["target"].agg(
        count="size", events="sum", event_rate="mean",
    ).reset_index().to_csv(output_dir / "late_history.csv", index=False)
    data.assign(income_missing=data["monthly_income"].isna().astype(int)).groupby("income_missing")["target"].agg(
        count="size", events="sum", event_rate="mean",
    ).reset_index().to_csv(output_dir / "income_missing_groups.csv", index=False)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=balance, x="target", y="count", ax=ax, color="#3972a5")
    ax.set(title="Распределение целевой переменной", xlabel="0 — нет события; 1 — есть событие", ylabel="Заявки")
    fig.tight_layout()
    fig.savefig(output_dir / "01_class_balance.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=missing_table, x="missing_percent", y="column", ax=ax, color="#b27037")
    ax.set(title="Доля пропусков", xlabel="Процент строк", ylabel="Признак")
    fig.tight_layout()
    fig.savefig(output_dir / "02_missingness.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlations, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Корреляции Спирмена между числовыми полями")
    fig.tight_layout()
    fig.savefig(output_dir / "03_correlations.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column in zip(axes, ["age", "monthly_income"]):
        values = data[column].dropna()
        if not values.empty:
            # Ограничение оси до 99-го перцентиля нужно только для читаемости графика.
            sns.histplot(values.clip(upper=values.quantile(.99)), bins=35, ax=ax)
        ax.set(title=f"Распределение {column}", xlabel=column, ylabel="Заявки")
    fig.tight_layout()
    fig.savefig(output_dir / "04_distributions.png", dpi=140)
    plt.close(fig)

    risk_share = float(balance.loc[balance.target == 1, "share_percent"].iloc[0])
    top_missing = missing_table.loc[missing_table.missing_count > 0].head(3)
    missing_text = ", ".join(f"{row.column}: {row.missing_percent:.2f}%" for row in top_missing.itertuples()) or "пропусков нет"
    if "target" in correlations and len(correlations) > 1:
        ranked = correlations["target"].drop(labels=["target"]).dropna().abs().sort_values(ascending=False)
        strongest = ranked.index[0] if not ranked.empty else "нет доступных числовых полей"
    else:
        strongest = "нет доступных числовых полей"
    report = f"""# Первичный анализ кредитного риска

Выборка: {n:,} строк, {len(data.columns)} столбцов в cleaned-слое. Метка 1 означает событие просрочки в горизонте двух лет.

## Распределение классов

Метка 0: {int(class_counts[0]):,} строк; метка 1: {int(class_counts[1]):,} строк ({risk_share:.2f}%). Доля = число строк с меткой / {n:,} × 100%.

Для оценки модели одной accuracy будет недостаточно: понадобятся ROC-AUC, precision, recall и разбор ошибок при выбранном пороге. Эти значения будут рассчитаны на отложенной выборке в следующей части проекта.

## Качество данных

Наибольшая доля пропусков: {missing_text}. Возраст 0 в cleaned заменяется на пропуск. Подстановку медианы здесь не делаем: она должна рассчитываться по обучающей части после разделения данных.

Совпадающих записей по доступным признакам и метке (без технического ID): {repeated:,}. Автоматически не удаляем: совпадение обезличенных показателей не доказывает, что это один человек. Категориальных полей в используемых признаках нет.

## Распределения и связи

Максимальная по модулю корреляция Спирмена с target среди отдельных числовых полей наблюдается для `{strongest}`. Корреляция описывает связь в этих данных и сама по себе не доказывает причинного влияния. Возможные выбросы по правилу 1.5×IQR перечислены в `outliers_iqr.csv`; удалять их автоматически нельзя, поскольку высокие значения могут отражать реальный риск.

## Ограничения для риск-менеджмента

Метка отражает кредитное событие, а не сумму потерь. Для расчёта ожидаемого денежного убытка нужны EAD и LGD; в этом наборе они не предоставлены. Возраст сохранён отдельно для аудита групп и исключён из файла входных признаков модели. Таблица `age_groups.csv` показывает только частоту событий по группам; различия в ней не доказывают дискриминации, а отсутствие различий не подтверждает справедливость модели.
"""
    (output_dir / "summary.md").write_text(report, encoding="utf-8")
