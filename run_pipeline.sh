#!/usr/bin/env bash
# Runs the whole lab from a clean MLflow database: steps 1-15 and the gate demo.
# Serving (steps 16-17) is separate because the server keeps running.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
export MLFLOW_DISABLE_AGENT_HINT=1

if [[ "${1:-}" == "--fresh" ]]; then
  rm -rf mlflow.db mlruns reports/registry_log.json
fi

python -m credit_lab.eda                     # steps 2-7
python -m credit_lab.train_baseline          # steps 8-12, baseline becomes v1
python -m credit_lab.tune                    # XGBoost sweep, v2 replaces v1 if it is better
python -m credit_lab.tune \
  --drop pay_1,pay_2,pay_3,pay_4,pay_5,pay_6 \
  --run-name xgboost_no_payment_history \
  --max-evals 8                              # weaker model, the gate should reject it
python -m credit_lab.evaluate                # step 13 + test AUC check
python -m credit_lab.batch_predict           # steps 14-15
