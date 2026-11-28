import numpy as np
import pandas as pd
import yaml

def load_params(params_path="params.yaml"):
    with open(params_path, "r") as f:
        return yaml.safe_load(f)

def calculate_psi(expected: pd.Series, actual: pd.Series, num_bins: int = 10) -> float:
    """
    Calculate Population Stability Index (PSI) between expected (train) and actual (later) distributions.
    10 bins with small epsilon to avoid division by zero.
    """
    expected = expected.dropna()
    actual = actual.dropna()

    # Determine quantile bins based on expected (train) data
    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(expected, percentiles)
    bin_edges = np.unique(bin_edges)

    # In case there are too few unique values, fallback to uniform spacing
    if len(bin_edges) < 2:
        bin_edges = np.linspace(expected.min(), expected.max() + 1e-5, num_bins + 1)

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Count occurrences in each bin
    expected_counts = pd.cut(expected, bins=bin_edges).value_counts(sort=False)
    actual_counts = pd.cut(actual, bins=bin_edges).value_counts(sort=False)

    # Proportions
    expected_prop = expected_counts / len(expected)
    actual_prop = actual_counts / len(actual)

    # Replace zeros with epsilon for numerical stability
    eps = 1e-4
    expected_prop = np.where(expected_prop == 0, eps, expected_prop)
    actual_prop = np.where(actual_prop == 0, eps, actual_prop)

    # Re-normalize
    expected_prop /= expected_prop.sum()
    actual_prop /= actual_prop.sum()

    # PSI calculation: sum((actual - expected) * ln(actual / expected))
    psi_value = np.sum((actual_prop - expected_prop) * np.log(actual_prop / expected_prop))
    return float(psi_value)

def compute_all_psi(train_df: pd.DataFrame, later_df: pd.DataFrame, numeric_cols: list) -> dict:
    psi_results = {}
    for col in numeric_cols:
        psi_results[col] = calculate_psi(train_df[col], later_df[col], num_bins=10)
    return psi_results

if __name__ == "__main__":
    params = load_params()
    train_df = pd.read_csv(params["processed_data"]["train_clean_path"])
    later_df = pd.read_csv(params["raw_data"]["later_path"])
    numeric_features = params["features"]["numeric"]

    psi_results = compute_all_psi(train_df, later_df, numeric_features)
    print("PSI Results per Feature:")
    for feat, psi in sorted(psi_results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {psi:.4f}")
    
    most_drifted = max(psi_results, key=psi_results.get)
    print(f"\nMost drifted feature: {most_drifted} (PSI: {psi_results[most_drifted]:.4f})")
