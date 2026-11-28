import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    """Verify GET /health returns 200 and status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"


def test_predict_valid_request():
    """Verify POST /predict succeeds on valid input with all required fields."""
    payload = {
        "items_in_order": 25,
        "aisle_distance_m": 120.0,
        "picker_exp_months": 18.0,
        "shelf_height_m": 1.45,
        "shift_hour": 14,
        "order_weight_kg": 12.5,
        "zone_type": "chilled",
        "shift": "Morning"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data["prediction"] > 0


def test_client_rule_items_in_order_exceeded():
    """Client Rule 1: items_in_order above 65 must be rejected with 422."""
    payload = {
        "items_in_order": 66,  # Exceeds max 65
        "aisle_distance_m": 120.0,
        "picker_exp_months": 18.0,
        "shelf_height_m": 1.45,
        "shift_hour": 14,
        "order_weight_kg": 12.5,
        "zone_type": "chilled",
        "shift": "Morning"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_client_rule_shelf_height_negative():
    """Client Rule 2: shelf_height_m below 0 must be rejected with 422."""
    payload = {
        "items_in_order": 20,
        "aisle_distance_m": 120.0,
        "picker_exp_months": 18.0,
        "shelf_height_m": -0.5,  # Negative shelf height
        "shift_hour": 14,
        "order_weight_kg": 12.5,
        "zone_type": "ambient",
        "shift": "Evening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_boundary_values():
    """Test boundary values: items_in_order exactly 65 and shelf_height_m exactly 0.0."""
    payload = {
        "items_in_order": 65,  # Boundary allowed
        "aisle_distance_m": 50.0,
        "picker_exp_months": 5.0,
        "shelf_height_m": 0.0,  # Boundary allowed
        "shift_hour": 8,
        "order_weight_kg": 2.0,
        "zone_type": "bulky",
        "shift": "Night"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
