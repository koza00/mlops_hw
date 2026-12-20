import numpy as np

from pipeline import (
    FEATURE_COLUMNS,
    build_pipeline,
    features_frame,
    load_pipeline,
    save_pipeline,
    split_features,
)


def test_pipeline_transforms_and_predicts(listings):
    x_train, x_test, y_train, y_test = split_features(listings)
    model = build_pipeline()
    model.fit(x_train, y_train)

    prepared = model.named_steps["prepare"].transform(x_test)
    predictions = model.predict(x_test)

    assert prepared.shape[0] == len(x_test)
    assert prepared.shape[1] > len(FEATURE_COLUMNS)
    assert len(predictions) == len(x_test)
    assert len(predictions) == len(y_test)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_predictions_match(tmp_path, listings):
    x_train, x_test, y_train, _ = split_features(listings)
    model = build_pipeline()
    model.fit(x_train, y_train)
    path = tmp_path / "model.pkl"
    save_pipeline(model, path)

    loaded = load_pipeline(path)
    original = model.predict(x_test)
    restored = loaded.predict(x_test)

    assert path.is_file()
    assert len(restored) == len(x_test)
    np.testing.assert_allclose(original, restored)


def test_features_frame_keeps_column_order():
    frame = features_frame(
        [
            {
                "room_type": "Entire home/apt",
                "accommodates": 3,
                "neighbourhood_cleansed": "Camden",
                "property_type": "Entire rental unit",
            }
        ]
    )
    assert list(frame.columns) == FEATURE_COLUMNS
    assert len(frame) == 1
