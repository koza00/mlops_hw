# Предсказание цены

Модель оценивает цену одной ночи в фунтах. На вход подаётся JSON с вместимостью, районом и типом жилья, в ответе поле `predicted_price`.

Обучение и предобработка живут в одном `sklearn` `Pipeline`: медиана и `StandardScaler` для чисел, константа `missing` и `OneHotEncoder` для категорий, дальше `Ridge`. Статистика преобразований считается только на train.

К проекту добавлены ноутбук `03_mlflow.ipynb`, каталог `tests`, workflow GitHub Actions и приложение Streamlit `app.py`.

## Как запустить

Команды из корня проекта. Файл `.env` уже должен лежать рядом: его собирают из `.env.example` и заполняют своими ключами. `train.py` читает этот файл сам.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python train.py
.\venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Пока API запущен, из второго окна:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -InFile examples\listing.json
```

Для `examples\listing.json` ответ `265.06321730848174`. Локальный сервер останавливается через Ctrl+C.

Запуск через Docker выполняется после остановки локального API: оба процесса используют порт 8000.

```powershell
docker compose up --build
docker compose down
```

Сервис `train` загружает CSV, записывает `artifacts/model.pkl` и завершает работу. Сервис `api` запускается после этого и принимает запросы на порту 8000. Тело запроса хранится в `examples\listing.json`.

Ноутбуки `01_training.ipynb`, `02_pipeline.ipynb` и `03_mlflow.ipynb` открывают интерпретатором из `venv`. Они тоже берут ключи из `.env`.

## MLflow

`03_mlflow.ipynb` читает данные из S3, делит выборку по `listing_id` и обучает `Pipeline` из `pipeline.py` при `alpha=1.0` и `alpha=10.0`. В каждом запуске сохраняются гиперпараметры, метрики на полном тесте и файл `pipeline/pipeline.pkl`. Сравнение запусков выводится через `mlflow.search_runs()`. Сервер MLflow и UI не нужны. Каталог `mlruns` в репозиторий не входит.

Ноутбук открывают из корня проекта ядром `venv`. После последовательного запуска ячеек в выводе видны оба запуска.

## Тесты

```powershell
.\venv\Scripts\python -m pytest
```

Тесты используют небольшой набор строк и mock для S3. Полное обучение, настоящий бакет и Docker для `pytest` не нужны.

## Streamlit

```powershell
.\venv\Scripts\streamlit run app.py
```

Приложение открывает `examples/predictions_baseline.csv` и `examples/predictions_new.csv`. В интерфейсе можно загрузить другой CSV с колонкой `predicted_price`. Считаются число объектов, среднее, медиана и разброс предсказаний. Строятся гистограммы и сравнение базовой и новой выборок. S3 и API для этого запуска не нужны.

## Данные

CSV читается из Yandex Object Storage.

- бакет `mlops26-course-bucket`
- ключ `prepared/listings.csv`
- endpoint `https://storage.yandexcloud.net`
- регион `ru-central1`

В таблице 20151 строка и три даты снимка. Один `listing_id` встречается несколько раз, поэтому train и test делятся по `listing_id` (`test_size=0.2`, `random_state=42`). Пересечение идентификаторов пустое. MAE, RMSE и R2 считаются по исходной цене на всех строках теста.

Признаки: `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `neighbourhood_cleansed`, `property_type`, `room_type`. Целевая переменная: `price`. Колонки `listing_id`, `snapshot_date`, `latitude` и `longitude` в обучении не используются.

На текущем разбиении: MAE 112.5353, RMSE 258.0617, R² 0.3026.

## Структура

```text
01_training.ipynb          обучение модели и расчет метрик на тесте
02_pipeline.ipynb          сохранение Pipeline и предсказание без повторного fit
03_mlflow.ipynb            два запуска Ridge и сравнение через MLflow
pipeline.py                чтение данных, Pipeline, разбиение выборки, метрики
train.py                   командный запуск обучения
api.py                     обработка POST /predict
app.py                     разбор CSV с предсказаниями
tests/                     проверки данных, Pipeline и POST /predict
.github/workflows/tests.yml  запуск pytest при push и pull_request
docker/train/Dockerfile    образ обучения
docker/api/Dockerfile      образ API
compose.yaml               последовательность сервисов train и api
examples/listing.json      пример тела запроса
examples/predictions_baseline.csv  пример базовой выборки для Streamlit
examples/predictions_new.csv       пример новой выборки для Streamlit
requirements.txt           список зависимостей
.env.example               имена переменных окружения
artifacts/                 каталог для model.pkl, в репозиторий не включается
```

## Переменные

Имена переменных указаны в `.env.example`. Значения ключей отсутствуют в коде, ноутбуках и `compose.yaml`.

`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY`.
