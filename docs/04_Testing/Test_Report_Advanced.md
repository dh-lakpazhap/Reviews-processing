# Дополнение к Test Report — 23.12.2026

Объект проверки: сохранённая модель ADV-23 SHA-256 c26292e8bb6f16c0ca0c88153bc6acb44b40f3597f32212790a788e0dd125f1b, прежнее ядро CSV и набор тестов PR №5.

| Проверка | Результат |
|---|---|
| python -m unittest discover -s tests -v | 20/20 Passed |
| test_data/valid.csv, сохранение числа и порядка строк | 20 строк, Passed |
| Предсказания | 10 negative, 6 positive, 4 neutral |
| Фильтр negative | 10 строк, Passed |
| Полная CSV-выгрузка | 20 строк, Passed |
| Выгрузка negative | 10 строк, Passed |
| Повторная загрузка файла модели | Предсказания идентичны, Passed |
| Macro-F1 ≥ 0,80 | Fail (0,6428) |
| Recall negative ≥ 0,85 | Pass (0,8935) |
| Полный браузерный E2E после замены | Not Run |
| Развёртывание новой модели в облаке | Not Run |

Тесты выполнены локально с scikit-learn 1.8.0; установленный Streamlit в среде отсутствует. Фактические результаты: `evidence/tests/advanced_unittest_2026-12-23.log`, `evidence/tests/advanced_functional_checks_2026-12-23.json`, `evidence/ml/advanced_test.json`. Исторические результаты от 20.12 сохранены в старых документах и не считаются проверками новой версии.

Отдельная независимая размеченная выборка отсутствует. Релиз не согласован с QA/аналитиком, полная приёмка не объявляется.
