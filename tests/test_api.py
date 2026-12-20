import json
from pathlib import Path

from fastapi.testclient import TestClient

from pipeline import build_pipeline, save_pipeline, split_features

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "listing.json"


def test_predict_endpoint(tmp_path, monkeypatch, listings):
    x_train, _, y_train, _ = split_features(listings)
    model = build_pipeline()
    model.fit(x_train, y_train)
    model_path = tmp_path / "model.pkl"
    save_pipeline(model, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    from api import app

    payload = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)
