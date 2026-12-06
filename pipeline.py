"""Чтение данных, обучение Pipeline и сохранение модели."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
NUMERIC_FEATURES = [
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RANDOM_STATE = 42
TEST_SIZE = 0.2

REQUIRED_ENV = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "S3_BUCKET",
    "S3_KEY",
)


def load_local_env() -> None:
    """Прочитать локальный .env. Уже заданные переменные не перезаписываются."""
    path = Path(__file__).resolve().parent / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


load_local_env()


def read_csv_from_s3() -> pd.DataFrame:
    """Прочитать CSV из S3."""
    load_local_env()
    missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    if missing:
        raise ValueError(
            "Не заданы переменные окружения: " + ", ".join(missing)
        )
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(
            connect_timeout=10,
            read_timeout=60,
            retries={"max_attempts": 2},
        ),
    )
    response = client.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"],
    )
    with response["Body"] as body:
        frame = pd.read_csv(body)
    expected = FEATURE_COLUMNS + [TARGET, "listing_id", "snapshot_date"]
    absent = [column for column in expected if column not in frame.columns]
    if absent:
        raise ValueError("В CSV нет колонок: " + ", ".join(absent))
    return frame


def build_pipeline() -> Pipeline:
    """Собрать импутацию, масштабирование, кодирование категорий и Ridge."""
    numeric_pipeline = Pipeline(
        [
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numbers", numeric_pipeline, NUMERIC_FEATURES),
            ("category", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("prepare", preprocessor),
            ("model", Ridge(random_state=RANDOM_STATE)),
        ]
    )


def split_listing_ids(frame: pd.DataFrame):
    """Разделить выборку по уникальным listing_id."""
    if "listing_id" not in frame.columns:
        raise ValueError("Для разбиения нужна колонка listing_id")
    ids = frame["listing_id"].drop_duplicates()
    train_ids, test_ids = train_test_split(
        ids.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    return set(train_ids), set(test_ids)


def split_features(frame: pd.DataFrame):
    """Вернуть признаки и цену для train и test."""
    train_ids, test_ids = split_listing_ids(frame)
    overlap = train_ids & test_ids
    if overlap:
        raise RuntimeError(f"listing_id попали в обе части: {len(overlap)}")
    train_mask = frame["listing_id"].isin(train_ids)
    test_mask = frame["listing_id"].isin(test_ids)
    features = frame[FEATURE_COLUMNS]
    target = frame[TARGET]
    return (
        features.loc[train_mask].copy(),
        features.loc[test_mask].copy(),
        target.loc[train_mask].copy(),
        target.loc[test_mask].copy(),
    )


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def features_frame(records: list[dict]) -> pd.DataFrame:
    """Собрать таблицу признаков для предсказания."""
    frame = pd.DataFrame(records)
    for column in NUMERIC_FEATURES:
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = frame[column].astype("object")
    return frame[FEATURE_COLUMNS]


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_pipeline(path: Path) -> Pipeline:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла модели: {path}")
    with path.open("rb") as file:
        return pickle.load(file)
