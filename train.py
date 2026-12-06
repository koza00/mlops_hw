"""Обучение модели и сохранение model.pkl."""

from pathlib import Path
from typing import Annotated

import typer

from pipeline import (
    build_pipeline,
    read_csv_from_s3,
    regression_metrics,
    save_pipeline,
    split_features,
    split_listing_ids,
)

app = typer.Typer()


@app.command()
def train(
    artifacts_dir: Annotated[
        Path,
        typer.Option(
            "--artifacts-dir",
            envvar="ARTIFACTS_DIR",
            help="Каталог для model.pkl. Локально это artifacts, в контейнере /artifacts.",
        ),
    ] = Path(__file__).resolve().parent / "artifacts",
) -> None:
    """Скачать CSV из S3, обучить sklearn Pipeline и сохранить model.pkl."""
    data = read_csv_from_s3()
    train_ids, test_ids = split_listing_ids(data)
    x_train, x_test, y_train, y_test = split_features(data)
    model = build_pipeline()
    model.fit(x_train, y_train)
    metrics = regression_metrics(y_test, model.predict(x_test))
    output = artifacts_dir / "model.pkl"
    save_pipeline(model, output)
    print(
        f"rows={len(data)} ids={data['listing_id'].nunique()} "
        f"train={len(x_train)} test={len(x_test)} "
        f"id_overlap={len(train_ids & test_ids)}"
    )
    print(
        f"MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} R2={metrics['r2']:.4f}"
    )
    print(f"Модель сохранена: {output}")


if __name__ == "__main__":
    app()
