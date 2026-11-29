import pytest
from fastapi.testclient import TestClient

import app.main as api


VALID_PAYLOAD = {
    "items_in_order": 25,
    "aisle_distance_m": 120.0,
    "picker_exp_months": 18.0,
    "shelf_height_m": 1.45,
    "shift_hour": 14,
    "order_weight_kg": 12.5,
    "zone_type": "chilled",
    "shift": "Morning",
}


class FakeModel:
    """Small stand-in for the trained sklearn pipeline in API unit tests."""

    def __init__(self, prediction=123.45, should_fail=False):
        self.prediction = prediction
        self.should_fail = should_fail
        self.received_frame = None

    def predict(self, frame):
        self.received_frame = frame.copy()
        if self.should_fail:
            raise RuntimeError("simulated model failure")
        return [self.prediction]


@pytest.fixture
def client():
    # TestClient manages the ASGI app lifecycle for each test.
    with TestClient(api.app) as test_client:
        yield test_client


def use_fake_model(monkeypatch, fake_model):
    monkeypatch.setattr(api, "get_model", lambda: fake_model)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_request_and_feature_order(client, monkeypatch):
    fake_model = FakeModel(prediction=123.45)
    use_fake_model(monkeypatch, fake_model)

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == {"prediction": 123.45}
    assert list(fake_model.received_frame.columns) == api.FEATURE_COLUMNS
    assert fake_model.received_frame.iloc[0].to_dict() == VALID_PAYLOAD


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("items_in_order", 66),
        ("shelf_height_m", -0.5),
    ],
)
def test_client_rules_return_422_without_calling_model(
    client, monkeypatch, field, invalid_value
):
    def model_must_not_be_called():
        pytest.fail("The model should not be called for invalid request data.")

    monkeypatch.setattr(api, "get_model", model_must_not_be_called)
    payload = VALID_PAYLOAD.copy()
    payload[field] = invalid_value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_extra_request_field_is_rejected(client, monkeypatch):
    def model_must_not_be_called():
        pytest.fail("The model should not be called for an invalid request schema.")

    monkeypatch.setattr(api, "get_model", model_must_not_be_called)
    payload = {**VALID_PAYLOAD, "record_id": "R001"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_required_field_is_rejected(client, monkeypatch):
    def model_must_not_be_called():
        pytest.fail("The model should not be called for an incomplete request.")

    monkeypatch.setattr(api, "get_model", model_must_not_be_called)
    payload = VALID_PAYLOAD.copy()
    payload.pop("shift")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_boundary_values_are_accepted(client, monkeypatch):
    fake_model = FakeModel(prediction=98.7)
    use_fake_model(monkeypatch, fake_model)
    payload = VALID_PAYLOAD.copy()
    payload["items_in_order"] = 65
    payload["shelf_height_m"] = 0.0

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": 98.7}


def test_unavailable_model_returns_503(client, monkeypatch):
    def unavailable_model():
        raise api.ModelUnavailableError("artifact not found at a local path")

    monkeypatch.setattr(api, "get_model", unavailable_model)

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Prediction model is unavailable. Check the API logs."
    }
    assert "local path" not in response.text


def test_prediction_exception_returns_500(client, monkeypatch):
    use_fake_model(monkeypatch, FakeModel(should_fail=True))

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction failed due to a model inference error."
    }
    assert "simulated model failure" not in response.text


def test_non_finite_prediction_returns_500(client, monkeypatch):
    use_fake_model(monkeypatch, FakeModel(prediction=float("nan")))

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 500
