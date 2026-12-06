## MLflow: Experiment Tracking, Model Registry and Serving

This lab uses [MLflow](https://mlflow.org/) to track every model trained on a
credit card dataset, register the models in the MLflow Model Registry, promote only
the models that pass a quality gate, and use the promoted model for batch and
real-time predictions (a local REST server and a Docker image).

The model predicts whether a credit card client will **miss next month's payment
(default)**, using their credit limit, demographics and the last six months of
bills, payments and repayment status.

> **Lab Assignment 6 submission.** Adapted from
> [Experiment_Tracking_Labs/Mlflow_Labs/Lab2](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab2)
> in the [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps) course
> repository. It follows the same 18 steps (load and explore the data, split it,
> a random forest baseline logged with MLflow, feature importance, register the
> model, promote it, an XGBoost + Hyperopt sweep with nested runs, batch inference,
> serving and real-time requests). The dataset, the preprocessing, the search space,
> the promotion rule and the automation are new. See
> [My Modifications](#my-modifications).

---

## Dataset

**Default of Credit Card Clients**
([UCI 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)),
from a bank in Taiwan, April to September 2005. It is not used in any of the
course labs.

- 30,000 clients, 23 inputs, one binary target.
- `LIMIT_BAL`: credit limit (NT dollars). `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`.
- `PAY_0, PAY_2..PAY_6`: repayment status from September back to April
  (-2 no use, -1 paid in full, 0 revolving credit, 1..8 months late).
- `BILL_AMT1..6`: bill statement amounts. `PAY_AMT1..6`: amounts paid.
- Target `default payment next month`: 22.1% of clients default.

The cleaned CSV is in [data/credit_default.csv](data/credit_default.csv)
(`python -m credit_lab.get_data` downloads it again from UCI).

---

## My Modifications

What changed from the original lab, and why:

- **New dataset and problem.** Credit default instead of wine quality. The target is
  already binary, so there is no `quality >= 7` threshold; the class balance (22%
  positive) makes it a harder problem than the wine data.
- **Preprocessing for this data.** `PAY_0` renamed to `pay_1` so it lines up with
  `bill_amt1`; undocumented `EDUCATION` codes (0, 5, 6) and `MARRIAGE` code 0 moved
  to "others"; `SEX` turned into an `is_male` indicator (like `is_red` in the
  original); 35 duplicate client records dropped so the same row cannot be in both
  train and test.
- **Stratified 60/20/20 split**, so train, validation and test all have the same
  22.1% default rate.
- **Validation set for choosing models, test set only once.** The original logs the
  baseline's *test* AUC and the sweep's *validation* AUC under the same `auc` name and
  then picks the best run across the whole experiment, which mixes the two. Here every
  candidate logs `val_auc`, the best run is picked among the children of its own
  sweep, and the test set is only used on the final champion.
- **Model registry aliases with a quality gate** instead of
  `transition_model_version_stage` (stages are deprecated in MLflow). Every model is
  registered, but it only gets the `@champion` alias if its validation AUC is at
  least 0.70 **and** beats the current champion. The old champion keeps
  `@previous_champion`. Each version is tagged with `val_auc`, `gate`,
  `gate_reason` and `status`.
- **A model the gate should reject.** An XGBoost sweep without the repayment history
  (`pay_1..pay_6`) is registered as v3 and the gate keeps v2. CI checks this.
- **Search space for this data.** The original lets `max_depth` go up to 100. Here it
  is 2 to 10, with `subsample` and `colsample_bytree` added, 32 trials with
  hyperopt's TPE and normal `Trials` (the original needs a Spark cluster for
  `SparkTrials`).
- **Batch inference that runs.** The original step 14 reads a Delta table from a
  `table_path` that is never defined. Here the batch is a CSV of 5,993 unseen clients,
  scored by the registry URI, with a risk band per client and a verification step.
- **Real-time requests are checked** against the batch predictions, and the champion
  is also built into a **Docker image** that serves the same REST API.
- **Scripts, tests and GitHub Actions** instead of only a notebook: 17 pytest tests,
  and a workflow that runs the whole lab, checks the gate, serves the model, builds
  the Docker image and writes a job summary.

---

## The Lab, Step by Step

All steps are in [src/credit_lab](src/credit_lab). `./run_pipeline.sh --fresh` runs
steps 1-15 in order.

### Step 1: Importing Data
[get_data.py](src/credit_lab/get_data.py) downloads the UCI zip, reads the `.xls`
(the real column names are on the second row) and saves it as a CSV.
[data.py](src/credit_lab/data.py) `load_raw()` reads the CSV.

### Step 2: Exploring Data
`python -m credit_lab.eda` prints the first rows, the size (29,965 clients after
dropping duplicates, 23 features) and the default rate.

### Step 3: Data Preprocessing
`preprocess()` in [data.py](src/credit_lab/data.py):

```python
df = raw.drop(columns=["ID"]).rename(columns={"PAY_0": "pay_1", "default payment next month": "default"})
df.columns = [c.lower() for c in df.columns]
df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})   # undocumented -> others
df["marriage"] = df["marriage"].replace({0: 3})                  # undocumented -> others
df["is_male"] = (df["sex"] == 1).astype(int)                     # indicator variable
df = df.drop(columns=["sex"]).drop_duplicates().reset_index(drop=True)
```

### Step 4: Data Visualization
![Target balance](assets/target_balance.png)

### Step 5: Define the Target
The target is already 0/1 (`default`). 6,630 of 29,965 clients (22.1%) default, so
AUC is used instead of accuracy (a model that always says "no default" would be 78%
accurate and useless).

### Step 6: Exploratory Data Analysis (EDA)
Box plots of each feature for the two groups (outliers hidden):

![Box plots](assets/eda_boxplots.png)

- `pay_1` (last month's repayment status) stands out: the median defaulter was
  already one month late, the median non-defaulter was not late.
- Defaulters have lower credit limits (median 90,000 vs 150,000) and pay smaller
  amounts each month (`pay_amt1` median 1,641 vs 2,474).
- Age and education look almost the same in both groups.

### Step 7: Checking for Missing Data
`df.isna().any().any()` is `False`; there are no missing values.

### Step 8: Data Splitting
`split()` gives 17,979 train, 5,993 validation and 5,993 test clients, stratified on
the target.

### Step 9: Building a Baseline Model
[train_baseline.py](src/credit_lab/train_baseline.py) trains a 10-tree random forest
in an MLflow run called `untuned_random_forest`. Like the original, the model is
wrapped so `predict()` returns the probability of default
([model_wrapper.py](src/credit_lab/model_wrapper.py)):

```python
class SklearnModelWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input, params=None):
        return self.model.predict_proba(model_input)[:, 1]

with mlflow.start_run(run_name="untuned_random_forest"):
    model = RandomForestClassifier(n_estimators=10, random_state=np.random.RandomState(123))
    model.fit(X_train, y_train)
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    mlflow.log_param("n_estimators", 10)
    mlflow.log_metric("val_auc", val_auc)
    mlflow.pyfunc.log_model(name="model", python_model=SklearnModelWrapper(model),
                            signature=signature, input_example=X_train.head(3), ...)
```

Validation AUC: **0.7450**.

### Step 10: Feature Importance Analysis
Saved as a table (`feature_importance.json`) and a plot in the run:

![Feature importance](assets/feature_importance.png)

`pay_1` is the most important feature, which matches the box plots.

### Step 11: Model Registration in the MLflow Model Registry
[registry.py](src/credit_lab/registry.py) registers the logged model as
`credit_default`, waits until the version is `READY` (instead of `time.sleep(15)`)
and tags it with its `val_auc`.

### Step 12: Promoting the Model (quality gate)
Instead of moving every model to "Production", `register_and_gate()` decides:

```python
def decide(candidate_auc, champion_auc, min_auc):
    if candidate_auc < min_auc:
        return False, f"validation AUC {candidate_auc:.4f} is below the minimum {min_auc:.2f}"
    if champion_auc is None:
        return True, f"first model, validation AUC {candidate_auc:.4f} >= {min_auc:.2f}"
    if candidate_auc <= champion_auc:
        return False, f"validation AUC {candidate_auc:.4f} does not beat the champion's {champion_auc:.4f}"
    return True, f"validation AUC {candidate_auc:.4f} beats the champion's {champion_auc:.4f}"
```

If it passes, the version gets `@champion` and the old champion gets
`@previous_champion`. The baseline is the first model and passes (0.7450 >= 0.70),
so it becomes **v1 @champion**. The model can now be loaded as
`models:/credit_default@champion`.

### Experiment with a New Model: XGBoost + Hyperopt
[tune.py](src/credit_lab/tune.py) runs a 32-trial TPE search inside a parent run
`xgboost_models`. Each trial is a nested run with XGBoost autologging (parameters
and the validation AUC curve), early stopping on the validation set, and the
trained booster logged as a model:

```python
with mlflow.start_run(run_name="xgboost_models") as parent:
    fmin(fn=objective, space=SEARCH_SPACE, algo=tpe.suggest, max_evals=32,
         trials=Trials(), rstate=np.random.default_rng(123))
    best = mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
        order_by=["metrics.val_auc DESC"], max_results=1).iloc[0]
```

The 32 trials range from 0.7784 to 0.7924 validation AUC. The best one
(`max_depth` 10, `learning_rate` 0.0103, `min_child_weight` 50, `subsample` 0.70,
`colsample_bytree` 0.81, stopped at 380 trees) is registered as **v2**. It beats the
champion (0.7924 > 0.7450), so v2 becomes `@champion` and v1 becomes
`@previous_champion`.

Then the same sweep runs **without the repayment history** (`pay_1..pay_6`), 8
trials. It reaches 0.7419, which does not beat 0.7924, so **v3 is registered but
rejected** and v2 stays the champion.

### Step 13: Model Inference and Evaluation
[evaluate.py](src/credit_lab/evaluate.py) loads `models:/credit_default@champion`
and scores the test set for the first time: **test AUC 0.7875**. It also scores
every registered version on the same test set (table below), logs a
`champion_test_evaluation` run with the ROC curve, and exits with an error if the
champion's test AUC is under 0.70.

![ROC curve](assets/roc_curve.png)

### Step 14: Batch Inference with the Deployed Model
[batch_predict.py](src/credit_lab/batch_predict.py) writes the 5,993 test clients
(without the label) to `outputs/new_clients.csv`, loads the champion by its registry
URI and adds a probability and a risk band to each client:

```text
 client_row  default_probability   risk
      27256             0.479206 review
      13358             0.098091    low
      27297             0.086420    low
```

Risk bands: low (< 0.2) 3,865 clients, review (0.2 to 0.5) 1,433, high (> 0.5) 695.

### Step 15: Batch Inference Result Verification
`verify()` checks that there is one prediction per client in the same order, every
probability is between 0 and 1, and the AUC against the true labels (0.7875) is the
same as in step 13.

### Step 16: Serving the Model for Real-Time Inference

```bash
export MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db
mlflow models serve -m models:/credit_default@champion --env-manager local -h 0.0.0.0 -p 5001
```

### Step 17: Performing Real-Time Inference with the Deployed Model
[request_predictions.py](src/credit_lab/request_predictions.py) waits for `/ping`,
sends clients to `/invocations` in the `dataframe_split` format and checks that the
answers match the batch predictions:

```python
response = requests.post("http://localhost:5001/invocations",
                         json={"dataframe_split": batch.to_dict(orient="split")})
served = response.json()["predictions"]
```

```text
 client_row   served    batch
      27256 0.479206 0.479206
      13358 0.098091 0.098091
...
OK: 8 served predictions match the batch predictions
```

### Step 18: Docker, Clean-Up and Conclusion
[export_model.py](src/credit_lab/export_model.py) copies the champion's files to
`serving/model/`, and the [Dockerfile](Dockerfile) installs the `requirements.txt`
that MLflow saved with the model and runs the same `mlflow models serve` command:

```bash
python -m credit_lab.export_model
docker build -t credit-default-serving .
docker run -p 5001:5001 credit-default-serving
```

Stop the server or container with Ctrl+C / `docker stop` when done.

---

## Results

### Model registry

| Version | Model | Validation AUC | Test AUC | Gate | Alias / status |
|---|---|---|---|---|---|
| v1 | Random forest, 10 trees (baseline) | 0.7450 | 0.7338 | passed | `@previous_champion` (archived) |
| **v2** | **XGBoost, best of 32 Hyperopt trials** | **0.7924** | **0.7875** | **passed** | **`@champion`** |
| v3 | XGBoost without repayment history (8 trials) | 0.7419 | 0.7308 | rejected | rejected |

All three are scored on the same 5,993 test clients
([reports/metrics.json](reports/metrics.json)). Tuning XGBoost adds about 0.05 AUC
over the baseline, and taking away the repayment history costs about as much, so the
last months' payment behaviour is the strongest signal in this data.

### MLflow tracking UI

`mlflow ui --backend-store-uri sqlite:///mlflow.db`. The `xgboost_models` parent run
expanded, with each trial's `val_auc`; the best trial (`bold-bee-73`) is linked to
`credit_default v2`:

![MLflow runs](assets/mlflow_runs.png)

### MLflow Model Registry

The three versions with their gate tags and aliases:

![MLflow model registry](assets/mlflow_registry.png)

### GitHub Actions

Every push runs [.github/workflows/mlflow.yml](.github/workflows/mlflow.yml):

| Job | Steps |
|---|---|
| `train` | pytest → EDA → baseline (v1) → sweep (v2) → weaker sweep, check the gate keeps v2 (v3) → evaluate the champion on test (fails under 0.70) → batch inference + verification → serve with `mlflow models serve` and check the REST answers → export the champion → job summary |
| `docker` | download the exported model → `docker build` → run the container → `POST /invocations` and check the answer |

A run on `main`, both jobs passing:

![GitHub Actions run](assets/github_actions_run.png)

The steps of the `train` job:

![GitHub Actions train steps](assets/github_actions_steps.png)

The job summary (visible when signed in to GitHub) has the registry table and the gate
decisions. On the Linux runner the AUCs differ from the numbers above in the third or
fourth decimal (v2: 0.7925 validation, 0.7882 test; v1: 0.7357 test; v3: 0.7420
validation) because of small floating-point differences between machines; every
gate decision is the same.

---

## Project Structure

```
mlops-mlflow-credit-default-lab/
├── .github/workflows/mlflow.yml   # CI: tests, full pipeline, gate check, serving, Docker
├── assets/                        # plots and screenshots used in this README
├── data/credit_default.csv        # UCI Default of Credit Card Clients (30,000 rows)
├── reports/metrics.json           # validation and test AUC of every registered version
├── src/credit_lab/
│   ├── config.py                  # paths, params.yaml, MLflow tracking setup
│   ├── get_data.py                # step 1: download from UCI, save CSV
│   ├── data.py                    # steps 1, 3, 8: load, clean, split
│   ├── eda.py                     # steps 2, 4, 6, 7: checks and plots
│   ├── model_wrapper.py           # predict() returns the probability of default
│   ├── train_baseline.py          # steps 9-10: random forest + feature importance
│   ├── registry.py                # steps 11-12: register + quality gate + aliases
│   ├── tune.py                    # XGBoost + Hyperopt sweep with nested runs
│   ├── evaluate.py                # step 13: champion on the test set
│   ├── batch_predict.py           # steps 14-15: batch inference + verification
│   ├── request_predictions.py     # step 17: call the served model
│   ├── export_model.py            # copy the champion for the Docker image
│   └── summary.py                 # markdown summary for GitHub Actions
├── tests/                         # 17 pytest tests
├── Dockerfile                     # serves the exported champion
├── params.yaml                    # split, baseline, sweep and gate settings
├── run_pipeline.sh                # runs steps 1-15
├── requirements.txt
└── requirements-dev.txt
```

---

## How to Run

### Prerequisites
- Python 3.12
- Docker (only for step 18)

### Step 1: Get the code and install

```bash
git clone https://github.com/PavanchytanyaD/mlops-mlflow-credit-default-lab.git
cd mlops-mlflow-credit-default-lab
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Step 2: Run the pipeline (steps 1-15)

```bash
./run_pipeline.sh --fresh
```

This creates `mlflow.db` (runs and registry) and `mlruns/` (model files), registers
v1, v2 and v3, and writes `reports/`, `assets/` and `outputs/`. It takes about two
minutes.

### Step 3: Look at the runs and the registry

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```

Open http://localhost:5050, choose **Model training**, then the `credit-default`
experiment and **Model registry**.

### Step 4: Serve the champion and send requests (steps 16-17)

```bash
export MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db
mlflow models serve -m models:/credit_default@champion --env-manager local -p 5001
```

In a second terminal:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m credit_lab.request_predictions --rows 20
```

### Step 5: Docker (step 18)

```bash
PYTHONPATH=src python -m credit_lab.export_model
docker build -t credit-default-serving .
docker run -p 5001:5001 credit-default-serving
```

### Step 6: Tests

```bash
pytest -v
```

The tests cover the preprocessing and the split, the gate rules, and a full
log → register → gate → load by alias → batch predict flow on a throwaway MLflow
database.

---

## Troubleshooting

- **`exec: uvicorn: not found` when serving.** `mlflow models serve` starts
  `uvicorn` from your `PATH`; activate the virtual environment first.
- **`RESOURCE_DOES_NOT_EXIST: Registered Model with name=credit_default not found`.**
  The serve and request commands need the same tracking database as the pipeline:
  set `MLFLOW_TRACKING_URI=sqlite:///$PWD/mlflow.db` from the project folder.
- **Port 5000 is busy on macOS.** AirPlay Receiver uses it; this lab uses 5050 for
  the UI and 5001 for serving.
- **Running the pipeline twice registers v4, v5, ...** Use
  `./run_pipeline.sh --fresh` to start from an empty database.
- **The MLflow UI opens on GenAI pages.** Switch to **Model training** at the top
  left to see runs and the model registry.
