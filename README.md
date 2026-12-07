# Прогноз отчисления студентов

Учебный FastAPI-бэкенд для прогноза и аналитики на [Student Dropout Prediction Dataset](https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset) от meharshanali. Датасет синтетический, лицензия CC0. В нём 10 000 записей, у 2 354 метка `Dropout=1`.

## Запуск

Из корня репозитория в виртуальном окружении Python 3.13:

```sh
python -m pip install -r requirements.txt
python train.py
python -m uvicorn app:app
```

Swagger: `http://127.0.0.1:8000/docs`. Для браузерного фронтенда с другим origin можно задать `CORS_ORIGINS`, например `http://localhost:9000`. Развёртывайте API с операциями импорта и удаления в доверенном окружении.

Модель создаётся в `artifacts/model_v3.joblib`. База SQLite создаётся в `artifacts/students.sqlite3` и заполняется новым CSV только один раз. Для контейнера задайте `STUDENT_DB_PATH` на постоянном томе. `MODEL_PATH` и `STUDENT_SEED_PATH` позволяют переопределить модель и исходный CSV.

Факультеты хранятся в `departments`, текущие показатели студентов — в отдельных колонках `students`, журнал загрузок — в `dataset_imports`. При первом запуске с предыдущей версией базы сервер переносит текущие записи из JSON в колонки внутри одной транзакции. Уже удалённые записи не восстанавливаются. Журнал фиксирует импорты после обновления, а разовый импорт исходного CSV в новую базу отображается как первая загрузка. Прогнозы вычисляются по запросу.

## Контракт для фронтенда

| Метод | Параметры и ответ |
|---|---|
| `GET /health` | `{"status":"ok"}`. |
| `GET /dashboard` | `semester=1..4`, `department=Science/Arts/Business/CS/Engineering`. Оба фильтра можно пропустить или передать `all`. Ответ содержит счётчики `total_students`, `normal_students`, `risk_students`, `critical_students`, показатели `indicators` и разбивку `departments` с полями `department`, `total`, `at_risk` (обычный и критический риск). |
| `GET /students` | Те же фильтры, плюс `zone=normal/risk/critical/all`, `offset` и `limit` (по умолчанию 100, максимум 1000). Ответ `{total, students}`. Строки идут от большей оценки риска к меньшей. |
| `GET /risks` | Те же фильтры курса и факультета и та же пагинация. Возвращает записи с обычным или критическим риском. |
| `GET /predict` | Поля из примера передаются параметрами URL без `Student_ID`. |
| `POST /predict` | Поля из примера передаются в JSON. `Student_ID` необязателен. |
| `GET /datasets/imports` | `offset` и `limit` (по умолчанию 100, максимум 1000). Ответ `{total, imports}`, новые загрузки первыми. У каждой записи есть `id`, `filename`, `imported_at` (UTC), `rows_total`, `rows_inserted` и `rows_updated`. |
| `POST /datasets/import` | `multipart/form-data`, поле `file`, CSV (UTF-8, запятая) или XLSX, до 10 МиБ и 50 000 строк. Воспользуйтесь шаблоном ниже. Каждый существующий ID в БД обновляется, новый добавляется. Весь файл проверяется до записи. Ответ `{imported}`. |
| `POST /students/delete` | JSON с ровно одним фильтром: `{"Student_ID":"1"}`, `{"Department":"Science"}` или `{"Semester":2}`. Последние два удаляют все совпадающие записи. Ответ `{deleted}`. Если указанный `Student_ID` отсутствует, сервер возвращает HTTP 404. |

Пример входа для `POST /predict`:

```json
{
  "Student_ID": "1",
  "Age": 22,
  "Gender": "male",
  "Internet_Access": true,
  "Study_Hours_per_Day": 3.36,
  "Attendance_Rate": 86.1,
  "Assignment_Delay_Days": 2,
  "Travel_Time_Minutes": 20.4,
  "Part_Time_Job": true,
  "Scholarship": true,
  "Stress_Index": 6,
  "Semester_GPA": 0.96,
  "CGPA": 0.9
}
```

- `Semester_GPA` и `CGPA` принимают дробные значения от 0 до 5 включительно. `Study_Hours_per_Day` и `Stress_Index` при отсутствии заменяются медианами обучающей выборки. В таблицах пропуски остаются `null`.
- `risk_percent` — оценка в диапазоне 0–100. Зоны: `normal` до 50% включительно, `risk` выше 50% до 75% включительно, `critical` выше 75%.
- `risk_factors` содержит до трёх полей. `effect_pp` показывает, на сколько процентных пунктов уменьшается оценка при замене одного признака типичным значением в обучающей выборке. Это реакция модели на изменение ввода.
- Для дашборда `average_assignment_delay_days` означает задержку сдачи, а `part_time_job_percent` — долю студентов с подработкой. Датасет не содержит длительности выполнения заданий и количества рабочих часов.

### Пример CSV для импорта

```csv
Age,Gender,Internet_Access,Study_Hours_per_Day,Attendance_Rate,Assignment_Delay_Days,Travel_Time_Minutes,Part_Time_Job,Scholarship,Stress_Index,Semester_GPA,CGPA,Semester,Department
20,female,yes,4.5,94,0,20,no,yes,3,4.7,4.5,2,CS
21,male,no,1.5,59,8,55,yes,no,9,1.1,1.3,Year 2,Science
```

Все столбцы из примера нужны в заголовке. В `Study_Hours_per_Day` и `Stress_Index` можно оставить пустые ячейки. Лишние столбцы игнорируются. Без столбца `Student_ID` сервер выдаёт новый UUID каждой строке при каждом импорте. Для обновления записей добавьте столбец `Student_ID` с непустыми уникальными идентификаторами.

## Обучение и отчёты

Сравниваем логистическую регрессию, случайный лес и градиентный бустинг со стратифицированным разбиением 80/20. Медианы, масштабирование и кодирование категорий подбираются внутри обучающих фолдов. Модель выбирается по average precision на пятикратной кросс-валидации.

`CGPA` хранится и отображается в аналитике. В модели используется `Semester_GPA`: корреляция между двумя оценками в обучающей выборке составляет 0,999, а отдельный вклад `CGPA` оказался пренебрежимо мал. После обновления выполните `python train.py`, чтобы пересоздать файл модели, затем перезапустите сервер. Оценки выше 4 принимаются по контракту, но лежат за пределами обучающей выборки.

- [Метрики и матрица ошибок](reports/metrics.json)
- [Матрица корреляций числовых признаков](reports/correlation.csv)
- [Важность признаков](reports/feature_importance.csv)

Интеграционные тесты запускаются после обучения:

```sh
python -m pip install httpx
python -m unittest discover -s tests -v
```
