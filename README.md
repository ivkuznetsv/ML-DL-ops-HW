# Прогноз цены жилья Airbnb в Лондоне

[![tests](https://github.com/ivkuznetsv/ML-DL-ops-HW/actions/workflows/tests.yml/badge.svg)](https://github.com/ivkuznetsv/ML-DL-ops-HW/actions/workflows/tests.yml)

Проект по курсу ML/DL Ops. Обучаю модель, которая предсказывает цену аренды за ночь по параметрам объявления на Airbnb, потом заворачиваю её в sklearn Pipeline и запускаю обучение и API в Docker. Эксперименты с параметрами модели записываются в MLflow, код проверяется тестами в GitHub Actions, а предсказания на новых данных можно разобрать в Streamlit приложении.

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

В том же бакете есть `prepared/listings.csv` - объявления за три даты (21.03, 19.06 и 17.09.2026, примерно по 6-7 тысяч на каждую) с теми же колонками. По нему в Streamlit приложении сравниваются предсказания на базовой (март) и новой (июнь, сентябрь) выборке.

## Структура проекта

```
.
├── notebooks/
│   ├── 01_training.ipynb   # чтение из S3, EDA, обучение и метрики (часть 2)
│   ├── 02_pipeline.ipynb   # sklearn Pipeline, сохранение и загрузка model.pkl (часть 3)
│   └── 03_mlflow.ipynb     # эксперименты в MLflow и их сравнение (ДЗ2, часть 1)
├── src/
│   ├── data.py             # чтение csv из S3 через boto3, очистка, X/y
│   ├── model.py            # сборка Pipeline, метрики, save/load model.pkl
│   ├── train.py            # скрипт обучения, его запускает Docker (часть 4)
│   ├── predict.py          # csv с предсказаниями для Streamlit (ДЗ2, часть 4)
│   └── analysis.py         # расчёты для Streamlit: PSI, KS, метрики, фильтры
├── api/
│   └── app.py              # FastAPI сервис с POST /predict (часть 5)
├── tests/                  # тесты pytest, без S3, Docker и полного обучения (ДЗ2, часть 2)
│   ├── conftest.py         # маленький синтетический датасет и обученный на нём пайплайн
│   ├── test_data.py        # s3 uri, чтение из S3 через mock, очистка данных
│   ├── test_model.py       # преобразования, число предсказаний, save/load model.pkl
│   ├── test_train.py       # src/train.py целиком, чтение из S3 подменено
│   ├── test_predict.py     # src/predict.py на локальном csv и с mock S3
│   ├── test_analysis.py    # расчёты дашборда: PSI, KS, метрики, фильтры
│   └── test_api.py         # POST /predict и /health через FastAPI TestClient
├── .github/
│   └── workflows/
│       └── tests.yml       # CI: pytest на каждый push и pull request (ДЗ2, часть 3)
├── app.py                  # Streamlit приложение для анализа предсказаний (ДЗ2, часть 4)
├── .streamlit/config.toml  # тема Streamlit: цвета, шрифт, светлая и тёмная тема
├── models/                 # сюда сохраняется model.pkl, в гит не попадает
├── data/predictions/       # csv с предсказаниями от src/predict.py, в гит не попадают
├── mlflow.db, mlartifacts/ # локальные запуски MLflow, появляются после 03_mlflow, в гит не попадают
├── Dockerfile.train        # образ для обучения
├── Dockerfile.api          # образ для API
├── compose.yaml            # сервисы train и api, общий volume для модели
├── requirements.txt        # всё для локальной работы
├── requirements-train.txt  # зависимости образа train
├── requirements-api.txt    # зависимости образа api
├── requirements-test.txt   # для тестов: train + api + pytest
├── pytest.ini              # настройки pytest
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
jupyter nbconvert --to notebook --execute --inplace notebooks/03_mlflow.ipynb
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

### Docker Compose: обучение и API

Нужен Docker с Compose v2. Ключи передаются через `.env` (или через `export` в терминале), compose сам подставляет их в переменные окружения контейнера. В `compose.yaml` и в образах ключей нет, `.env` исключён через `.dockerignore`.

```bash
cp .env.example .env   # и вписать ключи
docker compose up --build
```

Что происходит:
1. сервис `train` читает данные из S3, обучает Pipeline, пишет метрики в лог, сохраняет `model.pkl` в volume `models` и завершается с кодом 0
2. сервис `api` стартует только после этого (`depends_on` с `condition: service_completed_successfully`), подключает тот же volume (только на чтение) и при старте загружает из него готовую модель, без обучения
3. API доступно на `http://localhost:8000`, документация Swagger на `http://localhost:8000/docs`

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5136,
    "longitude": -0.1365,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ:

```json
{"predicted_price": 251.81}
```

Поля запроса такие же, как колонки в `train.csv` (без `listing_id`, `snapshot_date` и `price`):
- обязательные: `latitude`, `longitude` (должны быть в районе Лондона), `accommodates`, `neighbourhood_cleansed`, `property_type`, `room_type`
- `room_type` - одно из `Entire home/apt`, `Private room`, `Shared room`, `Hotel room`
- `bathrooms`, `bedrooms`, `beds`, `minimum_nights` можно не передавать, пропуски заполнит пайплайн
- если поле неправильное (например координаты не в Лондоне), API вернёт 422 с описанием ошибки

Ещё есть `GET /health`, он просто отвечает `{"status": "ok"}`.

Полезные команды:

```bash
docker compose ps -a                              # train: Exited (0), api: running
docker compose logs train                         # метрики обучения
docker compose run --rm train ls -la /app/models  # model.pkl в volume
docker compose down                               # остановить (volume с моделью остаётся)
docker compose down -v                            # остановить и удалить volume
```

API можно запустить и без Docker, если `models/model.pkl` уже есть (после `02_pipeline.ipynb` или `python -m src.train`):

```bash
uvicorn api.app:app --reload
```

### Эксперименты в MLflow

`notebooks/03_mlflow.ipynb` обучает Pipeline с разными гиперпараметрами и записывает каждый запуск в MLflow: параметры, метрики на тесте (и MAE на train), картинку с предсказаниями и сам обученный Pipeline как артефакт. В конце ноутбука запуски сравниваются через `mlflow.search_runs()`, а модель лучшего запуска загружается обратно из MLflow и проверяется.

MLflow используется просто как библиотека, отдельный сервер не нужен. Для запуска нужны только те же переменные для S3, что и для остальных ноутбуков:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_mlflow.ipynb
```

Запуски сохраняются в `mlflow.db` (sqlite) в корне проекта, модели и картинки в папку `mlartifacts/`, и то и другое в `.gitignore`. Если запустить ноутбук ещё раз, добавятся новые запуски, старые останутся в истории, а в таблицу сравнения в ноутбуке попадут только последние.

При желании запуски можно посмотреть в интерфейсе MLflow (для задания это не обязательно). Из корня проекта:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

и открыть http://127.0.0.1:5000.

### Тесты

Тесты лежат в `tests/` и запускаются из корня проекта одной командой:

```bash
pytest
```

Для тестов не нужны ключи S3, Docker, запущенный API и `models/model.pkl`:
- вместо настоящего датасета в `conftest.py` генерируется маленькая таблица (80 строк) с теми же колонками, пайплайн на ней учится за доли секунды
- `boto3.client` подменяется на `MagicMock`, так что чтение из S3 проверяется без сети
- API проверяется через FastAPI `TestClient`, модель для него сохраняется во временную папку

Что проверяется:
- `test_data.py` - разбор `s3://` URI, чтение csv из S3 по bucket/key и по URI (через mock), удаление выбросов и разделение на X и y
- `test_model.py` - шаги пайплайна; что после `ColumnTransformer` нет пропусков и числовые признаки отмасштабированы; что медианы для пропусков считаются только по train; что предсказаний столько же, сколько строк; пропуски и новые категории; метрики; сохранение в pkl и загрузка с теми же предсказаниями
- `test_train.py` - скрипт `src/train.py` целиком: чтение из S3 подменено, модель сохраняется по пути из `MODEL_PATH`
- `test_predict.py` - скрипт `src/predict.py`: файл на каждую дату выгрузки, все колонки на месте, предсказания совпадают с моделью, чтение из S3 через mock
- `test_api.py` - `POST /predict` (ответ совпадает с предсказанием модели, необязательные поля можно не передавать, неправильный запрос получает 422, ошибка модели даёт 500), `GET /health`, и что API не стартует без файла модели

Если нужны только тесты, без ноутбуков и MLflow, хватит `requirements-test.txt`:

```bash
pip install -r requirements-test.txt
pytest -v
```

### CI (GitHub Actions)

Тесты автоматически запускаются в GitHub Actions на каждый push в любую ветку и на каждый pull request в `main`. Workflow лежит в `.github/workflows/tests.yml`. Он забирает код репозитория, а дальше:
1. ставит Python 3.12 (с кэшем pip, чтобы зависимости не скачивались каждый раз заново)
2. ставит зависимости из `requirements-test.txt`
3. запускает `pytest -v`

Секреты, Docker, MLflow и данные из S3 в CI не нужны, поэтому в настройках репозитория ничего добавлять не надо. Результаты запусков видны во вкладке Actions: https://github.com/ivkuznetsv/ML-DL-ops-HW/actions/workflows/tests.yml, а значок вверху README показывает статус последнего запуска.

### Streamlit: анализ предсказаний

Приложение `app.py` нужно, чтобы посмотреть, что модель предсказывает на новых данных, и сравнить это с базовой выборкой. API и Docker для него не нужны, оно работает с готовыми csv.

**1. Сделать csv с предсказаниями.** Нужны ключи S3 (как для обучения) и обученная модель в `models/model.pkl` (после `python -m src.train` или `02_pipeline.ipynb`):

```bash
python -m src.predict
```

Скрипт берёт `prepared/listings.csv` из S3, добавляет колонку `predicted_price` и сохраняет по файлу на каждую дату выгрузки:

```
data/predictions/predictions_2026-03-21.csv   # март, на этих данных модель обучалась
data/predictions/predictions_2026-06-19.csv   # июнь
data/predictions/predictions_2026-09-17.csv   # сентябрь
```

Можно указать свой файл и модель: `python -m src.predict --input путь/или/s3://bucket/key.csv --model models/model.pkl --output-dir data/predictions`. Если в файле нет колонки `snapshot_date`, получится один `predictions.csv`.

**2. Запустить приложение:**

```bash
streamlit run app.py
```

Откроется http://localhost:8501. Если в `data/predictions/` уже есть файлы, приложение само предложит их в боковой панели: базовая выборка (например март) и новая (по умолчанию следующая по дате). Можно переключиться на «Свои файлы» и загрузить любые csv с колонкой `predicted_price`, остальные колонки необязательные. Оформление (цвета, шрифт, светлая и тёмная тема) лежит в `.streamlit/config.toml`.

Сверху фильтры по типу жилья, районам и диапазону предсказанной цены, они действуют сразу на обе выборки и на все вкладки:
- **Обзор** - карточки с числом объявлений, средней, медианой и PSI (с разницей к базе), вывод про сдвиг распределения, сглаженная плотность и ECDF двух выборок, сдвиг квантилей и таблица статистик, которую можно скачать
- **Сегменты** - доля объявлений и средняя предсказанная цена по типу жилья, как изменилась средняя предсказанная цена в каждом районе, что поменялось во входных признаках (средние и доля пропусков), карта предсказаний
- **Качество модели** - если в файлах есть настоящая цена (`price`, в csv от `src/predict.py` она есть): MAE, RMSE и R2 с разницей к базе, ошибка по диапазонам цены и по типу жилья, график реальная цена vs предсказание. По умолчанию метрики считаются по объявлениям до 1000 фунтов, как при обучении, это можно выключить слева
- **Данные** - сама таблица с предсказанием, ценой и ошибкой, её можно отсортировать и скачать с учётом фильтров

Все расчёты (PSI, KS, метрики, фильтры) вынесены в `src/analysis.py`, на них есть тесты в `tests/test_analysis.py`.

## Результаты

Лучшая модель из `01_training.ipynb` - HistGradientBoostingRegressor, обученный на `log1p(price)`, она и сохраняется в `model.pkl`. На тестовой выборке (20%):

| модель | MAE | RMSE | R2 |
|---|---|---|---|
| baseline (медиана) | 114.4 | 173.0 | -0.08 |
| Ridge | 67.9 | 110.1 | 0.56 |
| RandomForest | 62.9 | 101.7 | 0.63 |
| HistGradientBoosting | 61.0 | 98.9 | 0.65 |

Сравнение запусков из `03_mlflow.ipynb` (HistGradientBoosting с разными параметрами, тот же test):

| запуск | что менялось | MAE | RMSE | R2 | MAE на train |
|---|---|---|---|---|---|
| `hgb_default` | параметры по умолчанию | 61.04 | 98.86 | 0.646 | 48.31 |
| `hgb_slow` | learning_rate 0.05, 300 итераций | 61.37 | 99.19 | 0.644 | 45.13 |
| `hgb_small_trees` | 15 листьев, min_samples_leaf 40 | 61.78 | 100.59 | 0.634 | 54.52 |
| `hgb_big_trees` | 63 листа, min_samples_leaf 10 | 61.99 | 99.91 | 0.639 | 38.99 |
| `hgb_no_log` | без `log1p` таргета | 62.88 | 97.82 | 0.654 | 48.23 |

По MAE лучшими остались параметры по умолчанию, поэтому `model.pkl` и обучение в Docker не менялись. `hgb_big_trees` заметно переобучается (на train 39, на test 62). Модель без логарифма лучше по RMSE, но хуже по MAE, разбор этого есть в выводах ноутбука.

Сравнение предсказаний на выгрузках из `listings.csv` в Streamlit приложении (база - март):

| выгрузка | объявлений | медиана предсказания | медиана реальной цены | KS | PSI | MAE* | R2* |
|---|---|---|---|---|---|---|---|
| 21.03.2026 (база) | 5997 | 168.0 | 168.3 | - | - | 50.8 | 0.714 |
| 19.06.2026 | 7193 | 168.3 | 179.7 | 0.007 | 0.0013 | 64.2 | 0.618 |
| 17.09.2026 | 6961 | 167.2 | 175.0 | 0.008 | 0.0008 | 58.7 | 0.624 |

\* по объявлениям с ценой до 1000 фунтов. На марте метрики завышены, потому что большая часть этих объявлений была в train.

Что из этого видно:
- распределение предсказаний почти не меняется (PSI около 0.001, это намного меньше порога 0.1), средняя предсказанная цена во всех трёх выгрузках около 198 фунтов
- при этом реальные цены летом выросли (медиана 168 -> 180), а ошибка модели на июне больше, чем на тесте в ДЗ1 (MAE 64 против 61, R2 0.62 против 0.65). Признаков про сезон у модели нет, поэтому летнее подорожание она не видит
- во входных данных тоже есть изменения: в июне у 21% объявлений нет `bedrooms` (в марте 0.1%), а средний `minimum_nights` вырос с 2.2 до 3.5-3.7. Пропуски модель заполняет медианой, и на общем распределении предсказаний это почти не видно
- то есть если следить только за распределением предсказаний, такой сдвиг можно пропустить. Нужно смотреть и на входные признаки, и, когда появляются, на настоящие цены
