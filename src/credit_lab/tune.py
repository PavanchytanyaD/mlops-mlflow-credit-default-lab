"""Experiment with a new model: XGBoost + Hyperopt sweep, every trial is a nested MLflow run.

    python -m credit_lab.tune
    python -m credit_lab.tune --drop pay_1,pay_2,pay_3,pay_4,pay_5,pay_6 \
        --run-name xgboost_no_payment_history --max-evals 8

The original lab runs the sweep with SparkTrials, which needs a Spark cluster.
Here it uses hyperopt's normal Trials, so it runs on a laptop or a GitHub runner.
"""
import argparse

import mlflow
import mlflow.xgboost
import numpy as np
import xgboost as xgb
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from hyperopt.pyll import scope
from mlflow.models.signature import infer_signature
from sklearn.metrics import roc_auc_score

from credit_lab.config import load_params, setup_mlflow
from credit_lab.data import load_splits
from credit_lab.registry import register_and_gate

# The original space lets max_depth go up to 100, which only overfits on 18k rows.
# Depth 2-10 plus row/column sampling works better for this data.
SEARCH_SPACE = {
    "max_depth": scope.int(hp.quniform("max_depth", 2, 10, 1)),
    "learning_rate": hp.loguniform("learning_rate", np.log(0.01), np.log(0.3)),
    "min_child_weight": hp.loguniform("min_child_weight", -1, 4),
    "subsample": hp.uniform("subsample", 0.5, 1.0),
    "colsample_bytree": hp.uniform("colsample_bytree", 0.4, 1.0),
    "reg_alpha": hp.loguniform("reg_alpha", -5, 1),
    "reg_lambda": hp.loguniform("reg_lambda", -5, 2),
}


def make_objective(X_train, y_train, X_val, y_val, params):
    tuning = params["tuning"]
    train = xgb.DMatrix(data=X_train, label=y_train)
    validation = xgb.DMatrix(data=X_val, label=y_val)

    def objective(space):
        booster_params = {
            **space,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "seed": tuning["seed"],
            "nthread": 1,  # same result on every machine
        }
        with mlflow.start_run(nested=True) as child:
            # XGBoost stops when validation AUC has not improved for early_stopping_rounds
            booster = xgb.train(
                params=booster_params,
                dtrain=train,
                num_boost_round=tuning["num_boost_round"],
                evals=[(validation, "validation")],
                early_stopping_rounds=tuning["early_stopping_rounds"],
                verbose_eval=False,
            )
            val_pred = booster.predict(validation, iteration_range=(0, booster.best_iteration + 1))
            val_auc = roc_auc_score(y_val, val_pred)
            mlflow.log_metric("val_auc", val_auc)
            mlflow.log_param("model_type", "xgboost")
            mlflow.log_param("best_iteration", booster.best_iteration)
            info = mlflow.xgboost.log_model(
                booster,
                name="model",
                signature=infer_signature(X_train, val_pred[:5]),
                input_example=X_train.head(3),
            )
            mlflow.set_tag("model_uri", info.model_uri)
        # hyperopt minimizes the loss, so use -AUC
        return {"status": STATUS_OK, "loss": -val_auc, "run_id": child.info.run_id}

    return objective


def run_sweep(params, run_name, max_evals, drop=()):
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(params)
    if drop:
        X_train, X_val = X_train.drop(columns=list(drop)), X_val.drop(columns=list(drop))

    mlflow.xgboost.autolog(log_models=False, log_input_examples=False, silent=True)
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.log_param("max_evals", max_evals)
        mlflow.log_param("dropped_features", ",".join(drop) or "none")
        trials = Trials()
        fmin(
            fn=make_objective(X_train, y_train, X_val, y_val, params),
            space=SEARCH_SPACE,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=trials,
            rstate=np.random.default_rng(params["tuning"]["seed"]),
            show_progressbar=False,
        )
        # pick the best child of THIS sweep by validation AUC. The original lab
        # searched every run in the experiment by "auc", which mixed the baseline's
        # test AUC with the sweep's validation AUC.
        best = mlflow.search_runs(
            filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
            order_by=["metrics.val_auc DESC"],
            max_results=1,
        ).iloc[0]
        mlflow.log_metric("best_val_auc", best["metrics.val_auc"])
        mlflow.set_tag("best_run_id", best["run_id"])
    mlflow.xgboost.autolog(disable=True)

    print(f"{max_evals} trials, best validation AUC {best['metrics.val_auc']:.4f} (run {best['run_id']})")
    return best["run_id"], best["tags.model_uri"], float(best["metrics.val_auc"])


def main():
    params = load_params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=params["tuning"]["run_name"])
    ap.add_argument("--max-evals", type=int, default=params["tuning"]["max_evals"])
    ap.add_argument("--drop", default="", help="comma-separated features to leave out")
    args = ap.parse_args()
    drop = tuple(c for c in args.drop.split(",") if c)

    setup_mlflow()
    run_id, model_uri, val_auc = run_sweep(params, args.run_name, args.max_evals, drop)
    desc = f"XGBoost, best of {args.max_evals} Hyperopt trials"
    if drop:
        desc += f", without {', '.join(drop)}"
    register_and_gate(run_id, model_uri, val_auc, params, description=desc)


if __name__ == "__main__":
    main()
