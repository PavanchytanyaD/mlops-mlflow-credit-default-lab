"""Copy the champion's files out of MLflow so the Docker image can serve them.

    python -m credit_lab.export_model       # writes serving/model/
"""
import json
import shutil

import mlflow
from mlflow.tracking import MlflowClient

from credit_lab.config import ROOT, load_params, setup_mlflow


def main():
    params = load_params()
    setup_mlflow()
    reg = params["registry"]
    dst = ROOT / "serving" / "model"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    mv = MlflowClient().get_model_version_by_alias(reg["model_name"], reg["alias"])
    path = mlflow.artifacts.download_artifacts(f"models:/{reg['model_name']}@{reg['alias']}", dst_path=str(dst))
    info = {"model": reg["model_name"], "version": int(mv.version), "val_auc": mv.tags.get("val_auc")}
    (dst / "version.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"exported {reg['model_name']} v{mv.version} to {path}")


if __name__ == "__main__":
    main()
