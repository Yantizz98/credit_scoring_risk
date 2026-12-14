"""Собрать 8-страничный PDF и 12-слайдовую презентацию по результатам запуска."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NAVY = colors.HexColor("#17334E")
BLUE = colors.HexColor("#23619C")
GRAY = colors.HexColor("#667889")


def load_results(draft: bool) -> dict:
    paths = [ROOT / "artifacts/model_metadata.json", ROOT / "reports/model/test_metrics.csv",
             ROOT / "reports/model/validation_metrics.csv", ROOT / "reports/eda/class_balance.csv",
             ROOT / "reports/eda/missingness.csv"]
    if not draft:
        missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Нет результатов реального запуска: " + ", ".join(missing))
    if draft:
        return {"draft": True, "rows": "после загрузки CSV", "event": "после загрузки CSV",
                "model": "после обучения", "auc": "после обучения", "pr": "после обучения",
                "recall": "после обучения", "precision": "после обучения", "threshold": "после обучения",
                "fp": "после обучения", "fn": "после обучения", "latency": "после обучения",
                "comparison": [], "missing": [], "hypotheses": ["H1 — пока не проверена", "H2 — пока не проверена", "H3 — пока не проверена"]}

    info = json.loads(paths[0].read_text(encoding="utf-8"))
    tests = pd.read_csv(paths[1]); valid = pd.read_csv(paths[2]); balance = pd.read_csv(paths[3])
    missing = pd.read_csv(paths[4]).query("missing_count > 0").head(3)
    point = info["operating_point_test"]
    result = {
        "draft": False, "rows": sum(info["rows"].values()),
        "event": f"{float(balance.loc[balance.target == 1, 'share_percent'].iloc[0]):.2f}%",
        "model": info["model"], "auc": f"{point['roc_auc']:.4f}", "pr": f"{point['pr_auc']:.4f}",
        "recall": f"{point['recall']:.4f}", "precision": f"{point['precision']:.4f}",
        "threshold": f"{info['threshold']:.4f}", "fp": point["fp"], "fn": point["fn"],
        "latency": f"{info['inference_ms_p95_local']:.1f} мс (локально, p95)",
        "comparison": tests[["model", "roc_auc", "pr_auc", "recall", "f1"]].to_dict("records"),
        "missing": [f"{r.column}: {r.missing_percent:.1f}%" for r in missing.itertuples()],
    }
    baseline = float(valid.loc[valid.model == "Constant baseline", "pr_auc"].iloc[0])
    logistic = float(valid.loc[valid.model == "Logistic regression", "pr_auc"].iloc[0])
    others = valid.loc[~valid.model.isin(["Constant baseline", "Logistic regression"]), "pr_auc"]
    result["hypotheses"] = [
        f"H1: {'подтверждена' if logistic > baseline and others.max() > baseline else 'не подтверждена'} "
        f"(PR-AUC baseline {baseline:.4f}; logistic {logistic:.4f}; лучший альтернативный {others.max():.4f})",
    ]
    for label, file_name, group in [("H2", "late_history.csv", "late_history"),
                                    ("H3", "income_missing_groups.csv", "income_missing")]:
        path = ROOT / "reports/eda" / file_name
        if not path.is_file():
            result["hypotheses"].append(f"{label}: нет групповой таблицы")
            continue
        table = pd.read_csv(path).set_index(group)
        if not {0, 1}.issubset(set(table.index)):
            result["hypotheses"].append(f"{label}: недостаточно двух групп")
            continue
        p1, p0 = float(table.loc[1, "event_rate"]), float(table.loc[0, "event_rate"])
        n1, n0 = int(table.loc[1, "count"]), int(table.loc[0, "count"])
        delta = p1 - p0
        margin = 1.96 * math.sqrt(p1 * (1-p1) / n1 + p0 * (1-p0) / n0)
        supported = delta - margin > 0 if label == "H2" else abs(delta) > margin
        result["hypotheses"].append(
            f"{label}: {'подтверждена по критерию' if supported else 'не подтверждена по критерию'}; "
            f"разность {100 * delta:.2f} п.п., приближённый 95% интервал "
            f"[{100 * (delta-margin):.2f}; {100 * (delta+margin):.2f}] п.п."
        )
    return result


def font_name() -> str:
    candidates = [Path("C:/Windows/Fonts/arial.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    for candidate in candidates:
        if candidate.is_file():
            pdfmetrics.registerFont(TTFont("ReportFont", str(candidate)))
            return "ReportFont"
    raise FileNotFoundError("Для русскоязычного PDF требуется Arial или DejaVu Sans")


def diagram() -> Drawing:
    d = Drawing(460, 110)
    labels = ["Kaggle CSV", "PostgreSQL", "Train / test", "Модель", "Web"]
    for i, label in enumerate(labels):
        x = i * 95
        d.add(Rect(x, 38, 82, 43, fillColor=colors.HexColor("#E8F0F6"), strokeColor=BLUE))
        d.add(String(x+41, 54, label, textAnchor="middle", fontName="ReportFont", fontSize=8))
        if i < 4:
            d.add(Line(x+83, 60, x+94, 60, strokeColor=BLUE))
    d.add(String(230, 15, "raw → cleaned → features; выбор модели на validation; аудит по группам",
                 textAnchor="middle", fontName="ReportFont", fontSize=8, fillColor=GRAY))
    return d


def build_pdf(path: Path, r: dict) -> None:
    font = font_name()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyRu", fontName=font, fontSize=10.4, leading=15, spaceAfter=11))
    styles.add(ParagraphStyle(name="HeadingRu", fontName=font, fontSize=17, leading=22,
                              textColor=NAVY, spaceAfter=15))
    styles.add(ParagraphStyle(name="TitleRu", fontName=font, fontSize=25, leading=32,
                              alignment=TA_CENTER, textColor=NAVY, spaceAfter=22))
    p = lambda text: Paragraph(text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["BodyRu"])
    h = lambda text: Paragraph(text, styles["HeadingRu"])
    pages = []

    def page(title: str, *parts) -> None:
        if pages:
            pages.append(PageBreak())
        pages.append(h(title))
        pages.extend(p(part) if isinstance(part, str) else part for part in parts)

    cover = "ЧЕРНОВИК: результаты не рассчитаны" if r["draft"] else "Отчёт по выполненному расчёту"
    page("Кредитный скоринг: оценка риска", Spacer(1, 2*cm),
         Paragraph(cover, styles["TitleRu"]),
         "Итоговый проект курса «Инженер-архитектор в сфере искусственного интеллекта». "
         "Датасет Give Me Some Credit; цель — риск серьёзной просрочки в горизонте двух лет.",
         "Разработан учебный инструмент для приоритизации дополнительной проверки. Решение о выдаче кредита не автоматизируется.")
    page("1. Задача и критерии", "Бизнес-сценарий: специалист анализирует заявки, которым модель присвоила высокий скор. "
         "Ошибки первого и второго рода имеют разные операционные последствия: FP увеличивает число проверок, FN пропускает будущую просрочку.",
         "Критерии задания: ROC-AUC не ниже 0.75 и время одного прогноза меньше 200 мс. "
         "ML-метрики: PR-AUC, ROC-AUC, accuracy, precision, recall, F1 и матрица ошибок. "
         "Справедливость оценивается по доступным возрастным группам, но её нельзя объявить доказанной на одном датасете.",
         f"Статус критерия ROC-AUC: {r['auc']}; локальная оценка времени: {r['latency']}.")
    page("2. Архитектура и данные", diagram(),
         "Исходный CSV загружается в PostgreSQL: raw хранит текстовые исходные значения, cleaned — числовые поля, "
         "features — готовые признаки и индикаторы пропусков. Возраст сохраняется отдельно для аудита; источник признаков модели — model_input.csv.",
         "Поток: scripts/run_data_stage.py → train.py → artifacts/model.joblib → app.py. "
         "Контейнер промежуточной работы вынесен отдельно в ml-container/.",
         f"Всего строк: {r['rows']}; доля события: {r['event']}.")
    chart = ROOT / "reports/eda/01_class_balance.png"
    parts = ["EDA включает баланс классов, пропуски, корреляции, распределения и выбросы. "
             "Дубликаты по ID не допускаются; экстремальные значения не удаляются без объяснения происхождения.",
             "Наиболее заметные пропуски: " + (", ".join(r["missing"]) or "после загрузки CSV") + "."]
    if chart.is_file() and not r["draft"]:
        parts.append(Image(str(chart), width=12*cm, height=8*cm))
    page("3. Анализ качества данных", *parts)
    page("4. Эксперименты и гипотезы",
         "Случайное стратифицированное разделение: train 60%, validation 20%, test 20%. "
         "Импутация встроена в модели и обучается только на train. Для четырёх алгоритмов используются небольшие сетки параметров "
         "с кросс-валидацией на train. Выбор алгоритма — по PR-AUC на validation; выбор порога — по F2 там же.",
         *r["hypotheses"],
         "План A/B-теста: контроль — существующая ручная процедура; эксперимент — дополнительная приоритизация. "
         "Нужны случайное назначение, данные о решениях и затратах, исходы через два года. Эксперимент не проводился.")
    table_data = [["Алгоритм", "ROC-AUC", "PR-AUC", "Recall", "F1"]]
    for row in r["comparison"]:
        table_data.append([row["model"], *[f"{row[k]:.3f}" for k in ("roc_auc", "pr_auc", "recall", "f1")]])
    if not r["comparison"]:
        table_data.append(["После запуска", "—", "—", "—", "—"])
    table = Table(table_data, colWidths=[5.3*cm, 2.4*cm, 2.4*cm, 2.4*cm, 2.4*cm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EFF4F8")]),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    page("5. Сравнение моделей", "Базовая модель — логистическая регрессия. Дополнительные модели: дерево решений, "
         "случайный лес и градиентный бустинг. Константная модель нужна как ориентир. "
         "Таблица ниже сравнивает модели на отложенном test при едином пороге 0.5.", table,
         f"По PR-AUC на validation выбрана модель: {r['model']}.")
    curve = ROOT / "reports/model/precision_recall_test.png"
    parts = [f"Порог {r['threshold']} подобран по F2 на validation. На test при фиксированном пороге: "
             f"ROC-AUC {r['auc']}, PR-AUC {r['pr']}, precision {r['precision']}, recall {r['recall']}; "
             f"FP = {r['fp']}, FN = {r['fn']}.",
             "Сценарное изменение порога в веб-форме показывает нагрузку на проверки и число пропущенных событий. "
             "Без цены ошибки и объёмов кредитования оптимальность порога в деньгах не определяется."]
    if curve.is_file() and not r["draft"]:
        parts.append(Image(str(curve), width=12*cm, height=7*cm))
    page("6. Результаты и ошибки", *parts)
    page("7. Контроль рисков и выводы",
         "Возраст исключён из признаков обучения; на test отдельно рассчитываются частоты событий, полнота и ложноположительные сигналы по возрастным группам. Различия не являются доказательством дискриминации или её отсутствия.",
         "Нет даты заявки, EAD, LGD и подтверждённой стоимости действий. Невозможно доказать устойчивость по времени, "
         "посчитать денежные потери или выбрать экономически оптимальный порог. Для реального внедрения нужны "
         "актуальные данные, внешняя проверка, калибровка и утверждённые правила применения.",
         "Артефакты: raw/cleaned/features в PostgreSQL, отчёты и метрики, модель joblib, "
         "Streamlit-приложение и отдельный Docker-контейнер для промежуточной работы.")

    document = SimpleDocTemplate(str(path), pagesize=(21*cm, 29.7*cm), leftMargin=2.2*cm,
                                 rightMargin=2.2*cm, topMargin=2*cm, bottomMargin=2*cm)
    document.build(pages)


def build_presentation(path: Path, r: dict) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    draft_tag = " · ЧЕРНОВИК БЕЗ РЕЗУЛЬТАТОВ" if r["draft"] else ""

    def slide(title: str, lines: list[str], picture: Path | None = None):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        background = s.background.fill; background.solid(); background.fore_color.rgb = RGBColor(247, 250, 253)
        box = s.shapes.add_textbox(Inches(.7), Inches(.42), Inches(12), Inches(.7))
        para = box.text_frame.paragraphs[0]; para.text = title; para.font.name = "Arial"; para.font.size = Pt(27)
        para.font.bold = True; para.font.color.rgb = RGBColor(23, 51, 78)
        width = Inches(6.7) if picture is not None and picture.is_file() else Inches(11.9)
        body = s.shapes.add_textbox(Inches(.9), Inches(1.55), width, Inches(5.2))
        tf = body.text_frame; tf.word_wrap = True
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line; p.font.name = "Arial"; p.font.size = Pt(18)
            p.font.color.rgb = RGBColor(45, 59, 73); p.space_after = Pt(17)
        if picture is not None and picture.is_file() and not r["draft"]:
            s.shapes.add_picture(str(picture), Inches(7.9), Inches(1.6), width=Inches(4.5))
        footer = s.shapes.add_textbox(Inches(.7), Inches(7.05), Inches(12), Inches(.25))
        p = footer.text_frame.paragraphs[0]; p.text = f"Учебный проект · {len(prs.slides)}/12{draft_tag}"
        p.font.name = "Arial"; p.font.size = Pt(10); p.font.color.rgb = RGBColor(102, 120, 137)
        return s

    slide("Кредитный скоринг и управление риском", ["Give Me Some Credit · риск серьёзной просрочки на горизонте двух лет",
          "Цель: приоритизация дополнительной проверки заявки", "Учебный проект, не система выдачи кредитов"])
    slide("Постановка и критерии", ["ROC-AUC ≥ 0.75; инференс < 200 мс — цели из задания",
          "Риск-метрики: PR-AUC, recall, precision, FP и FN", "Стоимость ошибок не задана: бизнес-порог не оптимизируется"])
    s = slide("Архитектура решения", ["Kaggle → PostgreSQL → ML → веб-форма", "Контроль качества, хранение модели, аудит ошибок"])
    for i, (name, x) in enumerate([("Kaggle", 1), ("raw / cleaned / features", 3.4),
                                   ("Обучение", 7.0), ("Streamlit", 9.5)]):
        shape = s.shapes.add_shape(1, Inches(x), Inches(4.6), Inches(2.15), Inches(.7))
        shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor(221, 235, 246)
        shape.text = name
        if i < 3:
            arrow = s.shapes.add_textbox(Inches(x+2.17), Inches(4.8), Inches(.5), Inches(.3))
            arrow.text_frame.paragraphs[0].text = "→"
    slide("Источник и подготовка", [f"Записей: {r['rows']}; доля события: {r['event']}",
          "raw хранит исходные значения; cleaned — числовые; features — вычисленные признаки",
          "Заполнение пропусков обучается только на train"])
    slide("Качество исходных данных", ["Баланс классов и пропуски проверяются до обучения",
          "Выбросы анализируются и не удаляются автоматически", "Пропуски: " + (", ".join(r["missing"]) or "после запуска")],
          ROOT / "reports/eda/01_class_balance.png")
    slide("Три гипотезы", r["hypotheses"])
    slide("Схема эксперимента", ["Train 60% · validation 20% · test 20%",
          "4 алгоритма; подбор параметров по CV на train", "Выбор модели по PR-AUC, порога по F2 — на validation"])
    slide("Базовая и дополнительные модели", ["База: логистическая регрессия",
          "Альтернативы: дерево решений, случайный лес, градиентный бустинг",
          "Константная модель задаёт отправную точку"])
    slide("Выбор модели", [f"Модель: {r['model']}", f"ROC-AUC на test: {r['auc']}",
          f"PR-AUC на test: {r['pr']}", f"Время прогноза: {r['latency']}"],
          ROOT / "reports/model/precision_recall_test.png")
    slide("Порог и последствия ошибок", [f"Порог на validation: {r['threshold']}",
          f"Precision {r['precision']}; recall {r['recall']}",
          f"FP = {r['fp']} лишних проверок; FN = {r['fn']} пропущенных событий",
          "Порог без стоимости ошибок не объявляется экономически оптимальным"])
    slide("Ограничения и контроль", ["Возраст не входит в модель; ошибки проверяются по возрастным группам",
          "Нет временной проверки, EAD/LGD и доказанной калибровки PD",
          "Для внедрения нужны актуальный портфель и согласование риск-политики"])
    slide("Демонстрация и итог", ["Открыть веб-форму; нажать «Оценить риск»",
          "Изменить порог и сравнить FP/FN на отложенном test",
          "Итог: воспроизводимая оценка риска с отдельными ограничениями применения"])
    prs.save(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF-отчёт и презентация по фактическим результатам")
    parser.add_argument("--draft", action="store_true", help="Создать макеты без выдуманных метрик")
    args = parser.parse_args()
    results = load_results(args.draft)
    DOCS.mkdir(exist_ok=True)
    suffix = "_draft" if args.draft else ""
    pdf, pptx = DOCS / f"report{suffix}.pdf", DOCS / f"presentation{suffix}.pptx"
    build_pdf(pdf, results)
    build_presentation(pptx, results)
    print(f"Созданы {pdf.name} и {pptx.name}")


if __name__ == "__main__":
    main()
