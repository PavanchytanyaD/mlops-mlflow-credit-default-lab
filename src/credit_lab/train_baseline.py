"""Steps 9-12: baseline random forest, feature importance, register it.

    python -m credit_lab.train_baseline
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import credit_lab
from credit_lab.config import ASSETS, load_params, setup_mlflow
from credit_lab.data import load_splits
from credit_lab.model_wrapper import SklearnModelWrapper
from credit_lab.registry import register_and_gate

PACKAGE_DIR = str(Path(credit_lab.__file__).parent)


def feature_importance_table(model, columns):
    fi = pd.DataFrame(model.feature_importances_, index=columns, columns=["importance"])
    return fi.sort_values("importance", ascending=False)


def importance_plot(fi, path, top=15):
    fig, ax = plt.subplots(figsize=(7, 5))
    fi.head(top).iloc[::-1].plot.barh(ax=ax, legend=False, color="#4c72b0")
    ax.set_title("Random forest feature importance")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(params):
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(params)
    n_estimators = params["baseline"]["n_estimators"]
    seed = params["data"]["random_state"]

    with mlflow.start_run(run_name=params["baseline"]["run_name"]) as run:
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=np.random.RandomState(seed))
        model.fit(X_train, y_train)

        # compare models on the validation set; the test set is only used once,
        # on the final champion (step 13)
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("model_type", "random_forest")
        mlflow.log_metric("val_auc", val_auc)

        wrapped = SklearnModelWrapper(model)
        signature = infer_signature(X_train, wrapped.predict(None, X_train))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=wrapped,
            signature=signature,
            input_example=X_train.head(3),
            code_paths=[PACKAGE_DIR],
            pip_requirements=[
                f"scikit-learn=={__import__('sklearn').__version__}",
                f"cloudpickle=={__import__('cloudpickle').__version__}",
                f"pandas=={pd.__version__}",
            ],
        )

        # step 10: which features matter most
        fi = feature_importance_table(model, X_train.columns.tolist())
        ASSETS.mkdir(exist_ok=True)
        importance_plot(fi, ASSETS / "feature_importance.png")
        mlflow.log_table(fi.reset_index(names="feature"), "feature_importance.json")
        mlflow.log_artifact(str(ASSETS / "feature_importance.png"))
        print(fi.head(10))
        print(f"\nvalidation AUC: {val_auc:.4f}  (run {run.info.run_id})")

    return run.info.run_id, info.model_uri, val_auc


def main():
    params = load_params()
    setup_mlflow()
    run_id, model_uri, val_auc = train(params)
    register_and_gate(run_id, model_uri, val_auc, params, description="Baseline: random forest, 10 trees")


if __name__ == "__main__":
    main()
