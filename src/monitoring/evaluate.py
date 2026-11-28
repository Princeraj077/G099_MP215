import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

def evaluate_shift_groups(model_path="models/model.joblib", later_path="data/raw/later.csv", target_col="pick_seconds"):
    model = joblib.load(model_path)
    df = pd.read_csv(later_path)

    features = [
        "items_in_order", "aisle_distance_m", "picker_exp_months",
        "shelf_height_m", "shift_hour", "order_weight_kg",
        "zone_type", "shift"
    ]

    mae_by_shift = {}
    for shift_name, group in df.groupby("shift"):
        X_group = group[features]
        y_group = group[target_col]
        preds = model.predict(X_group)
        mae = mean_absolute_error(y_group, preds)
        mae_by_shift[shift_name] = float(mae)

    return mae_by_shift

def check_promotion_rule(v1_mae: float, v2_mae: float, threshold: float = 0.12):
    """
    Client's promotion rule: promote v2 only if its MAE on the last 30%
    is at least 12% lower than v1's MAE.
    """
    improvement = (v1_mae - v2_mae) / v1_mae
    should_promote = improvement >= threshold
    return should_promote, improvement

if __name__ == "__main__":
    mae_results = evaluate_shift_groups()
    print("MAE by shift group on later.csv:")
    for shift, mae in sorted(mae_results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {shift}: {mae:.4f}")
    worst_group = max(mae_results, key=mae_results.get)
    print(f"\nWorst-served group: {worst_group}")
