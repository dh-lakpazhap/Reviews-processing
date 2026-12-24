# Быстрый запуск — Reviews Insight

## Локальный запуск

Скачайте репозиторий или распакуйте его ZIP и откройте корневую папку в терминале. Модель `sentiment_model.joblib` уже находится рядом с `app.py`; API-ключи, GPU и повторное обучение не нужны. Рекомендуется Python 3.12; текущая итерация проверена также на Python 3.11.2.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Откройте Local URL из терминала, обычно **http://localhost:8501**.

### Проверка демо

По умолчанию выбрано **Демо**: 36 синтетических отзывов с вымышленными операторами и датами. Ожидаются прогнозы реальной ADV-23: **15 negative, 8 neutral, 13 positive**. Откройте вкладки **Обзор**, **Отзывы и выгрузка**, **О модели**; проверьте KPI, donut, график тем, сравнение операторов и динамику по датам.

Вкладка «Отзывы и выгрузка» поддерживает поиск по тексту, фильтры тональности, темы, оператора и периода. Можно скачать четыре CSV: все прогнозы, негативные отзывы, отфильтрованные отзывы с темами и сводку тем.

### Проверка собственного CSV

Выберите **CSV → Загрузить CSV** и загрузите, например, `test_data/valid.csv`. Ожидаются **20 отзывов: 10 negative, 4 neutral, 6 positive**. Базовый экспорт всегда содержит только `row_id,text,sentiment`.

Если CSV содержит `operator` или `date` (возможны также алиасы из `analytics.py`), появляются сравнение операторов, динамика по датам и соответствующие фильтры. Дополнительный экспорт с темами включает доступные метаданные и `themes`.

CSV должен быть UTF-8 с запятой как разделителем и содержать `text` либо `content`. Для демонстрации используйте разрешённые обезличенные данные. Старая онлайн-ссылка к P3-WC4 не является доказательством публикации этой новой локальной версии.

## Тесты и повторная оценка

Windows:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate_ml.py --output evidence/ml/advanced_model_rerun.json
```

macOS / Linux:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/evaluate_ml.py --output evidence/ml/advanced_model_rerun.json
```

Ожидается **37 пройдено**: исходные 20 тестов сохранены, добавлены тесты аналитики и ADV-23. ML-команда загружает сохранённую модель, восстанавливает исходное разбиение и не обучает модель заново.

Для повторного обучения ADV-23 с оценкой только validation:

```bash
python3 scripts/train_advanced_model.py --output /tmp/adv23_validation.joblib
```

Флаг `--evaluate-test` выполняет повторную оценку уже использованного test и записывает evidence; он не нужен для демо. Подбор параметров выполняется только на validation. Текущие цели: Macro-F1 ≥ 0.80 (не достигнута) и Recall negative ≥ 0.85 (выполнена).

## Завершение и ошибки

Ctrl+C останавливает локальный сервер. Если библиотека не найдена, повторите установку через Python созданного окружения. Если модель не найдена, восстановите `sentiment_model.joblib` из репозитория. Полная диагностика: [Runbook](docs/05_Guides/Runbook.pdf).

Доказательства текущей проверки: [browser E2E](evidence/tests/browser_checks_advanced.md), [локальные CSV/filter/export checks](evidence/tests/functional_checks_advanced_2026-12-20.json), [ML evidence](evidence/ml/advanced_model_evidence.json).
