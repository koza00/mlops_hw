"""Предсказание цены по сохраненной модели."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from pipeline import features_frame, load_pipeline

ROOT = Path(__file__).resolve().parent


class Listing(BaseModel):
    accommodates: float
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "model.pkl"))
    app.state.model = load_pipeline(path)
    yield


app = FastAPI(title="Airbnb price", lifespan=lifespan)


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing) -> Prediction:
    frame = features_frame([listing.model_dump()])
    predicted = float(app.state.model.predict(frame)[0])
    return Prediction(predicted_price=predicted)
