# Кредитный скоринг: учебный проект

Проект на данных [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data): подготовка признаков в PostgreSQL, сравнение моделей классификации, анализ ошибок и веб-форма для оценки одной заявки. Целевая колонка `target` обозначает серьёзную просрочку в течение двух лет. Постановка задачи и ограничения описаны в [документации](docs/risk_framing.md); численные результаты приведены в [PDF-отчёте](docs/report.pdf) и папке `reports/`.

## Структура проекта

```text
credit_scoring_risk/
├── data/raw/              исходный cs-training.csv (локально)
├── data/processed/        подготовленные CSV для модели и аудита
├── sql/                   слои PostgreSQL: raw, cleaned, features
├── src/credit_risk/       проверка данных, EDA, обучение и оценка моделей
├── scripts/               загрузка данных, подготовка, проверка и документы
├── train.py               обучение основной модели
├── app.py                 веб-форма Streamlit
├── api.py                 REST API FastAPI
├── artifacts/             обученная модель и её метаданные
├── reports/               графики, метрики, прогнозы и анализ ошибок
├── ml-container/          отдельное решение аттестации №4
├── tests/                 автоматические тесты
└── docs/                  постановка, архитектура, отчёт и инструкции
```

`model_input.csv` содержит метку и признаки; `audit_input.csv` хранит возраст для проверки ошибок по группам. Служебный ID и возраст не передаются в основную модель. Модель и агрегированные отчёты включены в подготовленный комплект для демонстрации; исходный CSV и выгрузки отдельных записей в публичный Git не добавляются.

## Быстрый запуск веб-формы

Команды выполняются в терминале PyCharm **из корня `credit_scoring_risk`**. Нужен установленный Python и виртуальное окружение. Локально проект проверялся с Python 3.14; Dockerfile использует Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Открыть `http://localhost:8501`. Вкладка «Оценка заявки» принимает признаки и показывает скор; на вкладке «Данные и качество модели» находятся справочные показатели и анализ порога. Если `.venv` уже создана и зависимости установлены, первые две команды повторять не нужно. Для этого запуска нужны файлы `artifacts/model.joblib`, `artifacts/model_metadata.json` и `reports/`, но не требуется повторное обучение или подключение к PostgreSQL.

## Полное воспроизведение расчётов

1. Положить `cs-training.csv` в `data/raw/`. Если доступ к конкурсу Kaggle настроен, можно запустить `python scripts/download_data.py`. Для расчёта метрик нужен именно обучающий CSV с известной меткой.
2. Создать пустую базу PostgreSQL `credit_risk` и передать строку подключения через переменную окружения `DATABASE_URL`. Пароль не записывать в файлы проекта.
3. Из корня проекта выполнить команды по порядку:

```powershell
.\.venv\Scripts\python.exe scripts\run_data_stage.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe scripts\build_deliverables.py
.\.venv\Scripts\python.exe scripts\check_results.py
```

Этап данных создаёт слои `raw`, `cleaned`, `features` и выгрузки в `data/processed/`. Обучение использует разделение train/validation/test, сохраняет модель в `artifacts/` и метрики в `reports/model/`. Скрипт документов формирует отчёт и технический вариант презентации; для защиты в `docs/presentation.pptx` сохранена версия в учебном шаблоне. Повторный запуск `build_deliverables.py` может перезаписать презентацию технической версией. Проверка `check_results.py` сверяет состав файлов, строки и критерии; при заданном `DATABASE_URL` также сверяет PostgreSQL.

Описание требований и схема обработки: [requirements_and_architecture.md](docs/requirements_and_architecture.md). Проверочные SQL-запросы: [03_checks.sql](sql/03_checks.sql). Подробная инструкция для повторного запуска: [ПОВТОРНЫЙ_ЗАПУСК.md](docs/ПОВТОРНЫЙ_ЗАПУСК.md).

## Тесты и API

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```

После запуска API документация доступна по адресу `http://127.0.0.1:8000/docs`. `POST /predict` принимает числовые поля заявки, пример находится в [api_example.json](docs/api_example.json). `GET /health` сообщает, доступна ли модель. Команды тестов и API выполняются отдельно.

Покрытие исполняемых строк для `api.py` и пакета `src/credit_risk`:

```powershell
.\.venv\Scripts\python.exe -m coverage run --source=src/credit_risk,api -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m coverage report -m
```

На проверенном комплекте — 61% (208 из 343 строк); `app.py`, вспомогательные скрипты и SQL в этот показатель не входят. При запуске в другой версии зависимостей результат нужно измерить заново.

## Аттестация №4 и Docker

В `ml-container/` лежит самостоятельная работа: `Dockerfile`, `train.py`, зависимости, папки `data/` и `out/`. В **отдельном архиве для сдачи аттестации** уже есть подготовленный CSV и результаты локального запуска. В публичной копии проекта CSV нужно предварительно получить через этап данных и скопировать в `ml-container/data/model_input.csv`.

Из папки `ml-container` в PowerShell:

```powershell
docker build -t ml-trainer .
$project = (Get-Location).Path
docker run --rm -v "${project}/data:/app/data:ro" -v "${project}/out:/app/out" ml-trainer
```

Контейнер должен вывести метрики и создать `out/model.joblib` и `out/metrics.json`. Код проверен локальным запуском Python; результат запуска Docker пока не подтверждён.

В корне проекта также есть `Dockerfile` для обучения основной модели на подготовленном CSV и `compose.yaml` для полного стека. Эти конфигурации не требуются для быстрого запуска веб-формы; их успешный запуск пока не подтверждён.

## Дополнительный аудит возраста

Эксперимент с включением возраста повторяется командой `python age_experiment.py` после подготовки локальных данных. Возраст по-прежнему не входит в основную модель; результаты на validation, ограничения и инструкция — в [отдельном описании](README_AGE_EXPERIMENT.md).

## Размещение и состав сдачи

Для итоговой аттестации по заданию нужны репозиторий GitHub с кодом, PDF-отчёт на 5–15 страниц и презентация на 10–15 слайдов. Проект опубликован в [GitHub](https://github.com/Yantizz98/credit_scoring_risk). `.gitignore` исключает `.venv`, `.env` и исходные CSV; пароли и токены не должны попадать в публикацию. Проверка состава и открытых ограничений приведена в [requirements_checklist.md](docs/requirements_checklist.md).

## Дополнительная проверка регрессии

Основная модель и цифры PDF-отчёта относятся к исходному сравнению. По замечанию к работе отдельно проверена чувствительность базовой регрессии к кодам 96/98 и длинным хвостам. Для воспроизведения после подготовки `model_input.csv`:

```powershell
.\.venv\Scripts\python.exe scripts\check_logistic_regression.py
```

Результат записывается в `reports/model/logistic_sensitivity.csv`; подробности и ограничения — в [дополнении к разбору](docs/review_followup.md). Это дополнительный эксперимент, а не переобучение основного артефакта.
