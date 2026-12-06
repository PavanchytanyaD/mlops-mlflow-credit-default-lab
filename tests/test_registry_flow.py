"""End to end on a tiny dataset with a throwaway MLflow database:
log -> register -> gate -> load by alias -> batch predict -> verify."""
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import credit_lab.registry as registry
from credit_lab.batch_predict import predict_batch, verify
from credit_lab.model_wrapper import SklearnModelWrapper
from credit_lab.request_predictions import payload

PARAMS = {"registry": {"model_name": "test_model", "alias": "champion", "min_val_auc": 0.6}}


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    exp = mlflow.create_experiment("test", artifact_location=(tmp_path / "mlruns").as_uri())
    mlflow.set_experiment(experiment_id=exp)
    monkeypatch.setattr(registry, "REPORTS", tmp_path / "reports")
    yield tmp_path
    mlflow.set_tracking_uri(None)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    y = pd.Series((X["a"] + 0.5 * rng.normal(size=400) > 0).astype(int))
    return X.iloc[:300], X.iloc[300:], y.iloc[:300], y.iloc[300:]


def log_forest(X, y, n_estimators):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=0).fit(X, y)
    wrapped = SklearnModelWrapper(model)
    with mlflow.start_run() as run:
        info = mlflow.pyfunc.log_model(
            name="model", python_model=wrapped,
            signature=infer_signature(X, wrapped.predict(None, X)),
        )
    return run.info.run_id, info.model_uri, model


def test_wrapper_returns_probabilities(data):
    X_train, X_test, y_train, _ = data
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X_train, y_train)
    p = SklearnModelWrapper(model).predict(None, X_test)
    assert p.shape == (len(X_test),)
    assert ((p >= 0) & (p <= 1)).all()
    assert not set(np.unique(p)) <= {0, 1}  # probabilities, not labels


def test_gate_promotes_then_rejects(tracking, data):
    X_train, X_test, y_train, y_test = data
    client = MlflowClient()

    run1, uri1, _ = log_forest(X_train, y_train, 20)
    r1 = registry.register_and_gate(run1, uri1, 0.80, PARAMS)
    assert r1["promoted"] and r1["version"] == 1

    run2, uri2, _ = log_forest(X_train, y_train, 5)
    r2 = registry.register_and_gate(run2, uri2, 0.75, PARAMS)
    assert not r2["promoted"]
    assert str(client.get_model_version_by_alias("test_model", "champion").version) == "1"
    assert client.get_model_version("test_model", "2").tags["gate"] == "rejected"

    run3, uri3, _ = log_forest(X_train, y_train, 50)
    r3 = registry.register_and_gate(run3, uri3, 0.85, PARAMS)
    assert r3["promoted"]
    assert str(client.get_model_version_by_alias("test_model", "champion").version) == "3"
    assert str(client.get_model_version_by_alias("test_model", "previous_champion").version) == "1"
    assert client.get_model_version("test_model", "1").tags["status"] == "archived"

    log = (tracking / "reports" / "registry_log.json").read_text()
    assert '"version": 3' in log


def test_batch_predictions_match_the_model(tracking, data):
    X_train, X_test, y_train, y_test = data
    run_id, uri, model = log_forest(X_train, y_train, 20)
    registry.register_and_gate(run_id, uri, 0.80, PARAMS)

    batch = X_test.reset_index(names="client_row")
    preds = predict_batch("models:/test_model@champion", batch)
    problems, auc = verify(preds, batch, y_test)

    assert problems == []
    assert auc == pytest.approx(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    assert set(preds["risk"].astype(str)) <= {"low", "review", "high"}


def test_verify_catches_bad_batches(data):
    _, X_test, _, y_test = data
    batch = X_test.reset_index(names="client_row")
    preds = batch[["client_row"]].assign(default_probability=0.5)
    preds.loc[preds.index[0], "default_probability"] = 1.5
    problems, _ = verify(preds.iloc[:-1], batch, y_test)
    assert any("predictions for" in p for p in problems)
    assert any("outside 0..1" in p for p in problems)


def test_request_payload_shape(data):
    _, X_test, _, _ = data
    body = payload(X_test.head(3))
    split = body["dataframe_split"]
    assert split["columns"] == ["a", "b"]
    assert len(split["data"]) == 3
