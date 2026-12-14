"""Демонстрационная панель кредитного риска на обученной модели."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.modeling import FEATURES  # noqa: E402


st.set_page_config(page_title="Кредитный риск", layout="wide")
st.title("Оценка кредитного риска")
st.caption("Учебный прототип: оценка события просрочки, сравнение моделей и контроль ошибок.")

model_path = ROOT / "artifacts/model.joblib"
metadata_path = ROOT / "artifacts/model_metadata.json"
if not model_path.is_file() or not metadata_path.is_file():
    st.info("Модель ещё не обучена. Подготовьте данные командой python scripts/run_data_stage.py, затем выполните python train.py.")
    st.stop()


@st.cache_resource
def load_model(path: str, modified: float):
    return joblib.load(path)


model = load_model(str(model_path), model_path.stat().st_mtime)
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
if metadata["feature_columns"] != FEATURES:
    st.error("Состав признаков модели не совпадает с версией приложения. Переобучите модель.")
    st.stop()

tab_application, tab_reference = st.tabs(["Оценка заявки", "Данные и качество модели"])

with tab_application:
    st.subheader("Новая заявка")
    st.write("Введите доступные сведения и нажмите «Оценить риск». Значения — пример для демонстрации интерфейса.")

    # Для обучения и оценки в приложении используется один и тот же порядок признаков.
    with st.form("application"):
        left, right, third = st.columns(3)
        with left:
            revolving = st.number_input("Использование кредитных линий", min_value=0.0, value=0.35, step=0.05)
            debt_ratio = st.number_input("Отношение долга к доходу (из датасета)", min_value=0.0, value=0.35, step=0.05)
            income_missing = st.checkbox("Месячный доход неизвестен")
            monthly_income = st.number_input("Месячный доход", min_value=0.0, value=5000.0, step=500.0,
                                             disabled=income_missing)
        with right:
            late_30_59 = st.number_input("Просрочки 30–59 дней", min_value=0, value=0)
            late_60_89 = st.number_input("Просрочки 60–89 дней", min_value=0, value=0)
            late_90 = st.number_input("Просрочки 90+ дней", min_value=0, value=0)
        with third:
            open_lines = st.number_input("Открытые кредитные линии", min_value=0, value=4)
            estate = st.number_input("Кредиты/линии на недвижимость", min_value=0, value=1)
            dependents_missing = st.checkbox("Количество иждивенцев неизвестно")
            dependents = st.number_input("Количество иждивенцев", min_value=0, value=0,
                                         disabled=dependents_missing)
        submitted = st.form_submit_button("Оценить риск", type="primary")

    if submitted:
        sample = {
            "revolving_utilization": revolving, "late_30_59": late_30_59,
            "debt_ratio": debt_ratio, "monthly_income": np.nan if income_missing else monthly_income,
            "open_credit_lines": open_lines, "late_90": late_90,
            "real_estate_loans": estate, "late_60_89": late_60_89,
            "dependents": np.nan if dependents_missing else dependents,
            "total_late_payments": late_30_59 + late_60_89 + late_90,
            "monthly_income_missing": int(income_missing), "dependents_missing": int(dependents_missing),
        }
        st.session_state["sample"] = sample
        st.session_state["score"] = float(model.predict_proba(pd.DataFrame([sample], columns=FEATURES))[0, 1])

    if "score" in st.session_state:
        score = st.session_state["score"]
        threshold = float(metadata["threshold"])
        left, right = st.columns(2)
        left.metric("Модельная оценка события", f"{score:.1%}")
        right.metric("Порог по validation", f"{threshold:.1%}")
        if score >= threshold:
            st.warning("Сигнал повышенного риска: заявка попала бы на дополнительную проверку.")
        else:
            st.success("Сигнал ниже порога проверки. Отсутствие сигнала не исключает просрочку.")
        st.caption("Это скор модели: калибровка как PD не подтверждена. Ожидаемый убыток и решение о выдаче кредита не рассчитываются.")

        # Показываем чувствительность скора к отдельному изменению поля, а не причинное объяснение.
        sample = st.session_state["sample"]
        comparison = []
        for key in ["revolving_utilization", "late_30_59", "late_60_89", "late_90",
                    "debt_ratio", "monthly_income", "open_credit_lines", "real_estate_loans", "dependents"]:
            altered = sample.copy()
            altered[key] = metadata["training_medians"][key]
            if key in {"late_30_59", "late_60_89", "late_90"}:
                altered["total_late_payments"] = sum(altered[field] for field in
                                                     ("late_30_59", "late_60_89", "late_90"))
            if key in {"monthly_income", "dependents"}:
                altered[f"{key}_missing"] = 0
            new_score = float(model.predict_proba(pd.DataFrame([altered], columns=FEATURES))[0, 1])
            comparison.append({"Признак": key, "Изменение скора, п. п.": round((score - new_score) * 100, 2)})
        st.subheader("Чувствительность оценки")
        st.dataframe(pd.DataFrame(comparison).sort_values("Изменение скора, п. п.", key=abs, ascending=False),
                     hide_index=True)
        st.caption("Каждый показатель по очереди заменён медианой обучающей выборки. Это сценарная проверка, "
                   "а не причинное объяснение и не рекомендация заёмщику.")


with tab_reference:
    st.divider()
    st.subheader("Качество и последствия порога на test")
    metrics_path = ROOT / "reports/model/test_metrics.csv"
    predictions_path = ROOT / "reports/model/test_predictions.csv"
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        st.dataframe(metrics[["model", "roc_auc", "pr_auc", "brier", "precision", "recall", "fp", "fn"]],
                     hide_index=True)
        st.caption("PR-AUC учитывает качество ранжирования редкого события; FP — лишние проверки, "
                   "FN — пропущенные просрочки. Все показатели на этом экране рассчитаны по отложенному test.")

    if predictions_path.is_file():
        predictions = pd.read_csv(predictions_path)
        if not predictions.empty:
            selected_threshold = st.slider("Сценарный порог проверки", 0.01, 0.99,
                                           round(float(np.clip(metadata["threshold"], 0.01, 0.99)), 2), 0.01)
            actual = predictions["observed"]
            scores = predictions["score"]
            decisions = (scores >= selected_threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(actual, decisions, labels=[0, 1]).ravel()
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Выявленные события (TP)", int(tp))
            col2.metric("Пропущенные события (FN)", int(fn))
            col3.metric("Лишние проверки (FP)", int(fp))
            col4.metric("Верно без сигнала (TN)", int(tn))
            st.write(f"Precision: {precision_score(actual, decisions, zero_division=0):.2%}; "
                     f"recall: {recall_score(actual, decisions, zero_division=0):.2%}; "
                     f"PR-AUC: {average_precision_score(actual, scores):.4f}.")
            st.caption("Изменение ползунка не переобучает модель. Новый порог выбран для демонстрации, "
                       "его качество на test нельзя считать независимой проверкой нового решения.")

    for path, title in [
        (ROOT / "reports/model/precision_recall_test.png", "Кривая precision–recall"),
        (ROOT / "reports/eda/01_class_balance.png", "Баланс событий"),
    ]:
        if path.is_file():
            st.subheader(title)
            st.image(str(path))

    group_path = ROOT / "reports/model/test_age_groups.csv"
    if group_path.is_file():
        st.subheader("Контроль ошибок по возрастным группам")
        st.dataframe(pd.read_csv(group_path), hide_index=True)
        st.caption("Возраст исключён из входных признаков модели. Различия по группам сами по себе не доказывают дискриминацию.")

    st.divider()
    st.caption("Источник: Give Me Some Credit (Kaggle). Дата заявок и величины EAD/LGD в используемых данных отсутствуют; "
               "исторический набор не отражает автоматически текущий портфель.")
