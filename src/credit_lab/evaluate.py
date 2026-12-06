"""Step 13: load the champion from the registry and check it on the test set.

    python -m credit_lab.evaluate

Also scores every registered version on the same test set, so the README table
compares them on equal terms, and fails if the champion's test AUC is under
`min_val_auc` (the CI quality gate).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import RocCurveDisplay, roc_auc_score

from credit_lab.config import ASSETS, REPORTS, load_params, setup_mlflow
from credit_lab.data import load_splits


def score_version(name, version, X_test, y_test):
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    cols = model.metadata.get_input_schema().input_names()
    return roc_auc_score(y_test, model.predict(X_test[cols]))


def main():
    params = load_params()
    setup_mlflow()
    reg = params["registry"]
    name, alias = reg["model_name"], reg["alias"]
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(params)
    client = MlflowClient()

    champion = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    champion_mv = client.get_model_version_by_alias(name, alias)
    test_pred = champion.predict(X_test)
    test_auc = roc_auc_score(y_test, test_pred)
    print(f"champion {name} v{champion_mv.version} test AUC: {test_auc:.4f}")

    rows = []
    for mv in sorted(client.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version)):
        rows.append({
            "version": int(mv.version),
            "description": mv.description,
            "val_auc": float(mv.tags.get("val_auc", "nan")),
            "test_auc": round(score_version(name, mv.version, X_test, y_test), 4),
            "gate": mv.tags.get("gate"),
            "status": mv.tags.get("status"),
        })
        print(rows[-1])

    with mlflow.start_run(run_name="champion_test_evaluation"):
        mlflow.log_param("model_version", champion_mv.version)
        mlflow.log_metric("test_auc", test_auc)
        fig, ax = plt.subplots(figsize=(5, 5))
        RocCurveDisplay.from_predictions(y_test, test_pred, ax=ax, name=f"{name} v{champion_mv.version}")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_title("Champion ROC curve on the test set")
        fig.tight_layout()
        ASSETS.mkdir(exist_ok=True)
        fig.savefig(ASSETS / "roc_curve.png", dpi=120)
        plt.close(fig)
        mlflow.log_artifact(str(ASSETS / "roc_curve.png"))

    REPORTS.mkdir(exist_ok=True)
    out = {
        "champion_version": int(champion_mv.version),
        "champion_test_auc": round(test_auc, 4),
        "test_rows": len(y_test),
        "versions": rows,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")

    if test_auc < reg["min_val_auc"]:
        print(f"FAIL: champion test AUC {test_auc:.4f} is below {reg['min_val_auc']}")
        sys.exit(1)
    print(f"OK: champion test AUC {test_auc:.4f} >= {reg['min_val_auc']}")


if __name__ == "__main__":
    main()
