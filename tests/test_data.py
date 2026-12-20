import io
import pandas as pd

from pipeline import (
    FEATURE_COLUMNS,
    TARGET,
    read_csv_from_s3,
    split_features,
    split_listing_ids,
)


class _Body:
    def __init__(self, payload: bytes) -> None:
        self._buffer = io.BytesIO(payload)

    def __enter__(self):
        return self._buffer

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._buffer.close()


class _FakeS3:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": _Body(self.payload)}


def test_read_csv_from_s3_uses_mock(monkeypatch, listings):
    payload = listings.to_csv(index=False).encode("utf-8")
    client = _FakeS3(payload)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("S3_BUCKET", "course-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")
    monkeypatch.setattr("pipeline.boto3.client", lambda *args, **kwargs: client)

    frame = read_csv_from_s3()

    assert client.calls == [("course-bucket", "prepared/listings.csv")]
    assert list(frame.columns) == list(listings.columns)
    assert len(frame) == len(listings)
    assert set(FEATURE_COLUMNS + [TARGET, "listing_id"]).issubset(frame.columns)


def test_split_keeps_listing_id_apart(listings):
    train_ids, test_ids = split_listing_ids(listings)
    x_train, x_test, y_train, y_test = split_features(listings)

    assert train_ids
    assert test_ids
    assert train_ids.isdisjoint(test_ids)
    assert list(x_train.columns) == FEATURE_COLUMNS
    assert list(x_test.columns) == FEATURE_COLUMNS
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) + len(x_test) == len(listings)
    train_rows = listings["listing_id"].isin(train_ids).sum()
    test_rows = listings["listing_id"].isin(test_ids).sum()
    assert int(train_rows) == len(x_train)
    assert int(test_rows) == len(x_test)
    assert "listing_id" not in x_train.columns
    assert "snapshot_date" not in x_test.columns
