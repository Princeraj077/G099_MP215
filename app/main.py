import json
import logging
import os
import sys
import time
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# Structured JSON Logging Setup (Lab P10)
# ---------------------------------------------------------
class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "props") and isinstance(record.props, dict):
            log_obj.update(record.props)
        return json.dumps(log_obj)

logger = logging.getLogger("warehouse_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

# ---------------------------------------------------------
# FastAPI App Initialization
# ---------------------------------------------------------
app = FastAPI(title="Warehouse Picking Time Prediction API", version="1.0")

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib")
model = None

def get_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
        else:
            fallback_path = os.path.join("models", "model.joblib")
            if os.path.exists(fallback_path):
                model = joblib.load(fallback_path)
            else:
                fallback_path2 = os.path.join("models", "models", "model.joblib")
                if os.path.exists(fallback_path2):
                    model = joblib.load(fallback_path2)
    return model

# ---------------------------------------------------------
# Pydantic Request Schema with Client Rules
# ---------------------------------------------------------
class OrderRequest(BaseModel):
    # Rule 1: items_in_order above 65 is impossible. Reject it.
    items_in_order: int = Field(..., le=65, description="Items in the order (max 65)")
    aisle_distance_m: float = Field(..., description="Walking distance in metres")
    picker_exp_months: float = Field(..., description="Picker experience in months")
    # Rule 2: shelf_height_m below 0 is always a typing mistake. Reject it.
    shelf_height_m: float = Field(..., ge=0.0, description="Average shelf height in metres (min 0)")
    shift_hour: int = Field(..., description="Hour of picking")
    order_weight_kg: float = Field(..., description="Order weight in kg")
    zone_type: str = Field(..., description="Storage zone: ambient, chilled, bulky")
    shift: str = Field(..., description="Shift: Morning, Evening, Night")

# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(order: OrderRequest):
    loaded_model = get_model()
    if loaded_model is None:
        raise HTTPException(status_code=500, detail="Model artifact not found")

    input_data = pd.DataFrame([order.model_dump()])
    
    start_time = time.time()
    try:
        pred_value = float(loaded_model.predict(input_data)[0])
    except Exception as e:
        logger.error(
            f"Prediction failed: {str(e)}",
            extra={"props": {"error": str(e)}}
        )
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    duration_ms = round((time.time() - start_time) * 1000, 2)

    # Log structured JSON to stdout without any personal identifying info
    logger.info(
        "Prediction made",
        extra={
            "props": {
                "event": "prediction",
                "items_in_order": order.items_in_order,
                "aisle_distance_m": order.aisle_distance_m,
                "picker_exp_months": order.picker_exp_months,
                "shelf_height_m": order.shelf_height_m,
                "shift_hour": order.shift_hour,
                "order_weight_kg": order.order_weight_kg,
                "zone_type": order.zone_type,
                "shift": order.shift,
                "prediction": pred_value,
                "latency_ms": duration_ms
            }
        }
    )

    return {"prediction": pred_value}
