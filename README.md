# Прогноз цены жилья Airbnb в Лондоне

Проект по курсу ML/DL Ops. Обучаю модель, которая предсказывает цену аренды за ночь по параметрам объявления на Airbnb, потом заворачиваю её в sklearn Pipeline и запускаю обучение и API в Docker.

## Задача

Регрессия. По характеристикам объявления (район, тип жилья, сколько гостей можно заселить, число спален и кроватей и т.д.) нужно предсказать `price` - цену за ночь в фунтах.

Метрики на тестовой выборке: MAE, RMSE и R2. MAE легко интерпретировать (на сколько фунтов в среднем ошибаемся), RMSE сильнее штрафует большие ошибки.

## Данные

Датасет лежит в S3 курса (Yandex Object Storage). Вручную ничего скачивать не надо, ноутбуки и скрипт обучения читают файл напрямую через boto3.

- endpoint: `https://storage.yandexcloud.net`
- bucket: `mlops26-course-bucket`
- key: `prepared/train.csv`
- то же самое в виде URI: `s3://mlops26-course-bucket/prepared/train.csv`

Это объявления Airbnb по Лондону на 21.03.2026, 5724 строки и 13 колонок:

| колонка | описание |
|---|---|
| `listing_id` | id объявления, в модели не используется |
| `snapshot_date` | дата выгрузки, во всём файле одна |
| `latitude`, `longitude` | координаты |
| `accommodates` | сколько гостей можно заселить |
| `bathrooms`, `bedrooms`, `beds` | число ванных, спален и кроватей |
| `minimum_nights` | минимальный срок аренды в ночах |
| `neighbourhood_cleansed` | район Лондона (33 значения) |
| `property_type` | тип жилья (51 значение) |
| `room_type` | Entire home/apt, Private room, Shared room, Hotel room |
| `price` | целевая переменная, цена за ночь |

Что видно сразу: в `bedrooms`, `beds`, `bathrooms` и `minimum_nights` есть пропуски, а у `price` длинный хвост (медиана примерно 170, максимум больше 23 тысяч), так что выбросы придётся как-то обрабатывать.

В том же бакете есть `prepared/listings.csv` - объявления за три даты (март, июнь и сентябрь 2026). Его можно будет использовать в ДЗ2 для сравнения старой и новой выборки.

## Структура проекта

```
.
├── notebooks/
│   ├── 01_training.ipynb   # чтение из S3, EDA, обучение и метрики (часть 2)
│   └── 02_pipeline.ipynb   # sklearn Pipeline, сохранение и загрузка model.pkl (часть 3)
├── src/
│   ├── data.py             # чтение csv из S3 через boto3, очистка, X/y
│   ├── model.py            # сборка Pipeline, метрики, save/load model.pkl
│   └── train.py            # скрипт обучения, его запускает Docker (часть 4)
├── api/                    # FastAPI сервис с POST /predict (часть 5)
├── models/                 # сюда сохраняется model.pkl, в гит не попадает
├── Dockerfile.train        # образ для обучения
├── compose.yaml            # сервис train и volume для модели
├── requirements.txt        # всё для локальной работы (ноутбуки + обучение)
├── requirements-train.txt  # только то, что нужно для обучения, ставится в образ
├── .env.example            # шаблон переменных окружения
├── .dockerignore
├── .gitignore
└── README.md
```

## Настройка S3

Ключи в репозитории не хранятся, всё передаётся через переменные окружения:

- `AWS_ACCESS_KEY_ID` - ключ доступа
- `AWS_SECRET_ACCESS_KEY` - секретный ключ
- `AWS_DEFAULT_REGION` - регион, для Yandex Cloud это `ru-central1`
- `S3_ENDPOINT_URL` - адрес хранилища, `https://storage.yandexcloud.net`
- `S3_BUCKET` - имя бакета
- `S3_KEY` - путь к файлу в бакете
- `S3_URI` - необязательно, можно указать файл целиком как `s3://bucket/key`, тогда `S3_BUCKET` и `S3_KEY` не используются (только для `src/train.py`)

Проще всего скопировать шаблон в `.env` и вписать туда ключи. Файл `.env` добавлен в `.gitignore`, так что в гит он не уйдёт.

```bash
cp .env.example .env
```

Можно и просто экспортировать переменные в терминале перед запуском:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
```

boto3 сам берёт `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` из окружения, поэтому в коде ключей нет.

## Запуск

Я использовал Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Ноутбуки в `notebooks/` запускаются по порядку сверху вниз (Kernel -> Restart & Run All), перед этим должен быть заполнен `.env` или экспортированы переменные из раздела про S3. Можно прогнать и без интерфейса:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_training.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_pipeline.ipynb
```

`02_pipeline.ipynb` сохраняет обученный Pipeline в `models/model.pkl`. Внутри пайплайна вся предобработка (`ColumnTransformer`) и модель, так что для предсказания достаточно загрузить файл и вызвать `predict` на таблице с исходными колонками:

```python
import pickle

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

model.predict(X)  # X - DataFrame с колонками как в train.csv, без price
```

### Обучение скриптом

То же самое, что в ноутбуках, но одной командой: чтение из S3, очистка, обучение Pipeline, метрики на тесте и сохранение в `models/model.pkl`.

```bash
python -m src.train
```

### Обучение в Docker

Нужен Docker с Compose v2. Ключи передаются через `.env` (или через `export` в терминале): compose сам подставляет их в переменные окружения контейнера. В `compose.yaml` и в образе ключей нет, `.env` исключён через `.dockerignore`.

```bash
cp .env.example .env   # и вписать ключи
docker compose up --build train
```

Контейнер читает данные из S3, обучает модель, пишет метрики в лог, сохраняет `model.pkl` в volume `models` (подключён в `/app/models`) и завершается с кодом 0. Проверить статус и что модель на месте:

```bash
docker compose ps -a
docker compose run --rm train ls -la /app/models
```

Пример запроса к API добавлю в части 5.

## Результаты

Лучшая модель из `01_training.ipynb` - HistGradientBoostingRegressor, обученный на `log1p(price)`, она и сохраняется в `model.pkl`. На тестовой выборке (20%):

| модель | MAE | RMSE | R2 |
|---|---|---|---|
| baseline (медиана) | 114.4 | 173.0 | -0.08 |
| Ridge | 67.9 | 110.1 | 0.56 |
| RandomForest | 62.9 | 101.7 | 0.63 |
| HistGradientBoosting | 61.0 | 98.9 | 0.65 |
