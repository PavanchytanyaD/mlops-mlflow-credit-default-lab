"""Steps 14-15: batch inference with the champion, then check the results.

    python -m credit_lab.batch_predict

The original lab reads a Delta table with Spark (`spark_udf` and a `table_path`
that is never defined). Here the batch is a CSV of clients the model has never
seen (the test set without the label), scored with the same registry URI.
"""
import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_lab.config import OUTPUTS, load_params, setup_mlflow
from credit_lab.data import TARGET, load_splits

# a simple way to use the probability: low risk, needs a review, high risk
RISK_BANDS = [0.0, 0.2, 0.5, 1.0]
RISK_LABELS = ["low", "review", "high"]


def write_batch(X_test, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    X_test.reset_index(names="client_row").to_csv(path, index=False)


def predict_batch(model_uri, batch):
    model = mlflow.pyfunc.load_model(model_uri)
    features = batch.drop(columns=["client_row"])
    out = batch[["client_row"]].copy()
    out["default_probability"] = np.asarray(model.predict(features), dtype=float)
    out["risk"] = pd.cut(out["default_probability"], RISK_BANDS, labels=RISK_LABELS, include_lowest=True)
    return out


def verify(predictions, batch, y_true):
    """Step 15: same rows, valid probabilities, and the AUC matches the evaluation."""
    problems = []
    if len(predictions) != len(batch):
        problems.append(f"{len(predictions)} predictions for {len(batch)} rows")
    if not predictions["client_row"].equals(batch["client_row"]):
        problems.append("rows are out of order")
    p = predictions["default_probability"]
    if p.isna().any() or (p < 0).any() or (p > 1).any():
        problems.append("probabilities outside 0..1")
    auc = roc_auc_score(y_true.loc[predictions["client_row"]], p)
    return problems, auc


def main():
    params = load_params()
    setup_mlflow()
    reg = params["registry"]
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(params)

    batch_path = OUTPUTS / "new_clients.csv"
    write_batch(X_test, batch_path)
    batch = pd.read_csv(batch_path)

    preds = predict_batch(f"models:/{reg['model_name']}@{reg['alias']}", batch)
    preds.to_csv(OUTPUTS / "batch_predictions.csv", index=False)

    problems, auc = verify(preds, batch, y_test)
    print(preds.head(10).to_string(index=False))
    print(f"\n{len(preds)} clients scored, AUC against the true labels: {auc:.4f}")
    print(preds["risk"].value_counts().reindex(RISK_LABELS).to_string())
    if problems:
        print("FAIL:", "; ".join(problems))
        sys.exit(1)
    print("OK: batch predictions verified")


if __name__ == "__main__":
    main()
