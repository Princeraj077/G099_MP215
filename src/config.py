
from pathlib import Path
import yaml

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_params():
    """Load project configuration from params.yaml."""

    params_path = PROJECT_ROOT / "params.yaml"

    with open(params_path, "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    if not isinstance(params, dict):
        raise ValueError("params.yaml must contain a YAML mapping.")

    return params
