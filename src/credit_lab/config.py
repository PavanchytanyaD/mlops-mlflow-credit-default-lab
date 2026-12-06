import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"

EXPERIMENT_NAME = "credit-default"
DEFAULT_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"


def load_params(path=PARAMS_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def setup_mlflow():
    """Point MLflow at the local sqlite database (or MLFLOW_TRACKING_URI if set)."""
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        # keep the run and model files in <repo>/mlruns, whatever folder the script runs from
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    return uri
