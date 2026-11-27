# Источники и описание данных

В актуальных работах №1–5 использую Loan Approval Classification Data и A database of mechanical properties of steels. [Проверка уникальности наборов](uniqueness_check.json).

## Классификация: Loan Approval Classification Data

Автор **taweilo**; [первичный источник Kaggle](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data).

- Файл `raw/loan_data.csv`: 45 000 строк, 14 столбцов, сохранён без изменений.
- Kaggle download API при подготовке вернул HTTP 404. Файл получен из [публичной копии с фиксированным commit](https://github.com/dpidaparthi/loan-approval-classification/blob/379a24f61cd5d9f032415b14a5797f30cf1d4a05/data/loan_data.csv).
- SHA256: `67cca604cd71cbd605014f721d078d20d44d726d625945591450733535f9868a`.
- Прямое побайтовое сравнение с недоступной загрузкой Kaggle не выполнено; SHA256 относится к включённой копии.
- Условия использования определяются исходным набором Kaggle; новая лицензия на данные не назначается.

Описание набора указывает синтетическое происхождение и расширение SMOTENC. Возможная зависимость синтетических объектов ограничивает интерпретацию holdout. Цель — исторический статус заявки; она не эквивалентна будущему дефолту.

| Столбец | Смысл |
|---|---|
| `person_age` | Возраст |
| `person_gender` | Пол |
| `person_education` | Образование |
| `person_income` | Годовой доход |
| `person_emp_exp` | Стаж |
| `person_home_ownership` | Тип владения жильём |
| `loan_amnt` | Запрашиваемая сумма кредита, вход классификации |
| `loan_intent` | Цель кредита |
| `loan_int_rate` | Ставка; исключена для сценария до её назначения |
| `loan_percent_income` | Отношение запрашиваемой суммы к доходу |
| `cb_person_cred_hist_length` | Длительность кредитной истории |
| `credit_score` | Кредитный рейтинг |
| `previous_loan_defaults_on_file` | Наличие прошлых дефолтов |
| `loan_status` | Цель: 1 — одобрено, 0 — отказ |

Для классификации используется 12 входных столбцов; `loan_amnt` входит в состав признаков.

## Регрессия №1–5 — A database of mechanical properties of steels

Birbilis, N., Ghorbani, M., Zhao, S. (2025). *A database of mechanical properties of steels*. Версия 1, лицензия CC BY 4.0. [Mendeley Data](https://doi.org/10.17632/jmwb9ddd43.1).

- `raw/steel_properties.xlsx` содержит 3 234 записи. Исходный XLSX сохранён без изменений. SHA256 `eaa89971150cff2bd97d8a1fe20b21e908731fcf755b37155608b1200235b484`.
- Цель `yield_strength` — предел текучести в МПа. Числовые признаки — массовые доли Al, Cu, Mn, N, Ni, Ti, S, Fe, Zr, P, Si, V, Mo, Co, C, Nb, B и Cr.
- В вариантах с обработкой из `Processing condition` извлекаю шесть бинарных признаков операций. Предел прочности, пластичность и опубликованные кластеры обработки в признаках отсутствуют.
- После удаления 1 291 повтора по названию, составу, описанию обработки и цели остаётся 1 943 записи. GroupShuffleSplit и GroupKFold группируют записи по 18 массовым долям, округлённым до шести знаков. В train 1 596 строк и 276 составов, в test 347 строк и 70 составов. [Протокол №1](../results/steel/protocol.json).

## Уникальность и воспроизводимость

28 ноября 2026 года сверены названия и ссылки в обоих столбцах датасетов на семи вкладках. Для Loan Approval и набора по стали дублей не обнаружено. [Общая таблица](https://docs.google.com/spreadsheets/d/1szg1vYr3MLq8eqCejGbvVOdF7t87slb3h2x8qv2e-So/edit?gid=0).

Оба исходных файла включены в репозиторий. Скрипт `download_data.py` проверяет SHA256 и при необходимости восстанавливает файлы. Общие разбиения зафиксированы в [протоколе первой работы](../results/steel/protocol.json).
