import json
import logging
import math
import os
import sys
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Project paths and model features
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Keep this order aligned with the FEATURES list used during model training.
FEATURE_COLUMNS = [
    "items_in_order",
    "aisle_distance_m",
    "picker_exp_months",
    "shelf_height_m",
    "shift_hour",
    "order_weight_kg",
    "zone_type",
    "shift",
]


# ---------------------------------------------------------------------------
# Structured JSON logging
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Format each log record as one JSON line for container stdout."""

    def format(self, record: logging.LogRecord) -> str:
        log_object = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        extra_properties = getattr(record, "props", None)
        if isinstance(extra_properties, dict):
            log_object.update(extra_properties)

        return json.dumps(log_object, default=str)


logger = logging.getLogger("warehouse_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(JSONFormatter())
    logger.addHandler(stream_handler)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Warehouse Picking Time Prediction API",
    version="1.0",
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
class ModelUnavailableError(RuntimeError):
    """Raised when the trained model cannot be located or loaded."""


_model: Any | None = None
_model_lock = Lock()


def _get_model_candidates() -> list[Path]:
    """Return stable model paths, independent of the shell's working directory.

    MODEL_PATH can be used to explicitly select the champion artifact. A
    relative MODEL_PATH is interpreted relative to the repository root.
    The second default path supports the nested location in the current repo
    tree while the artifact is being standardized.
    """
    configured_path = os.getenv("MODEL_PATH")

    if configured_path:
        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return [path.resolve()]

    return [
        PROJECT_ROOT / "models" / "model.joblib",
        PROJECT_ROOT / "models" / "models" / "model.joblib",
    ]


def get_model() -> Any:
    """Load and cache the model pipeline on the first prediction request."""
    global _model

    if _model is not None:
        return _model

    # Prevent two simultaneous first requests from loading the artifact twice.
    with _model_lock:
        if _model is not None:
            return _model

        candidates = _get_model_candidates()
        model_path = next((path for path in candidates if path.is_file()), None)

        if model_path is None:
            searched_paths = ", ".join(str(path) for path in candidates)
            raise ModelUnavailableError(
                f"Model artifact was not found. Searched: {searched_paths}"
            )

        try:
            loaded_model = joblib.load(model_path)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Could not load model artifact at {model_path}: {exc}"
            ) from exc

        if not callable(getattr(loaded_model, "predict", None)):
            raise ModelUnavailableError(
                f"Loaded artifact at {model_path} does not provide predict()."
            )

        _model = loaded_model
        logger.info(
            "Model artifact loaded",
            extra={"props": {"event": "model_loaded", "model_path": str(model_path)}},
        )
        return _model


# ---------------------------------------------------------------------------
# Request schema and client-side validation
# ---------------------------------------------------------------------------
class OrderRequest(BaseModel):
    # Require exactly the eight documented fields; reject unexpected fields.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Client rule 1: orders cannot contain more than 65 items.
    items_in_order: int = Field(
        ...,
        le=65,
        description="Number of items in the order (maximum 65)",
    )
    aisle_distance_m: float = Field(..., description="Walking distance in metres")
    picker_exp_months: float = Field(..., description="Picker experience in months")

    # Client rule 2: shelf height cannot be negative.
    shelf_height_m: float = Field(
        ...,
        ge=0.0,
        description="Average shelf height in metres (minimum 0)",
    )
    shift_hour: int = Field(..., description="Hour of picking")
    order_weight_kg: float = Field(..., description="Order weight in kilograms")
    zone_type: str = Field(..., description="Storage zone: ambient, chilled, or bulky")
    shift: str = Field(..., description="Shift: Morning, Evening, or Night")


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, str]:
    """Lightweight process-health endpoint required by the project."""
    return {"status": "ok"}


@app.post("/predict")
def predict(order: OrderRequest) -> dict[str, float]:
    """Return the model's pick_seconds prediction for one order."""
    try:
        loaded_model = get_model()
    except Exception as exc:
        logger.error(
            "Prediction model is unavailable",
            extra={
                "props": {
                    "event": "model_unavailable",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            },
        )
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable. Check the API logs.",
        ) from exc

    # Explicit feature selection prevents accidental column-order changes and
    # ensures that record_id, date, and target columns never enter the model.
    request_values = order.model_dump()
    input_data = pd.DataFrame(
        [{feature: request_values[feature] for feature in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )

    start_time = perf_counter()
    try:
        raw_prediction = loaded_model.predict(input_data)
        prediction = float(raw_prediction[0])

        # JSON cannot represent NaN or infinity as valid numeric values.
        if not math.isfinite(prediction):
            raise ValueError("The model returned a non-finite prediction.")

    except Exception as exc:
        logger.error(
            "Model prediction failed",
            extra={
                "props": {
                    "event": "prediction_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            },
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to a model inference error.",
        ) from exc

    latency_ms = round((perf_counter() - start_time) * 1000, 2)

    # One structured JSON log entry per successful prediction. No customer
    # identity or raw request payload is written to the logs.
    logger.info(
        "Prediction made",
        extra={
            "props": {
                "event": "prediction",
                "prediction": prediction,
                "latency_ms": latency_ms,
            }
        },
    )

    return {"prediction": prediction}
