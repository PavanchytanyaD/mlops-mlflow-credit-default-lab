"""Steps 11-12: register a model and decide if it becomes the champion.

The original lab moves every registered model to the "Production" stage. Stages
are deprecated in MLflow (aliases replace them), and promoting without a check
means a worse model can replace a better one. Here every candidate is registered,
but it only gets the `champion` alias when it passes the gate:

  1. its validation AUC is at least `min_val_auc`, and
  2. it beats the current champion's validation AUC (if there is a champion).

The old champion keeps the `previous_champion` alias, so going back is one call.
"""
import json
import time

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from credit_lab.config import REPORTS


def decide(candidate_auc, champion_auc, min_auc):
    """Return (promote, reason). champion_auc is None when there is no champion yet."""
    if candidate_auc < min_auc:
        return False, f"validation AUC {candidate_auc:.4f} is below the minimum {min_auc:.2f}"
    if champion_auc is None:
        return True, f"first model, validation AUC {candidate_auc:.4f} >= {min_auc:.2f}"
    if candidate_auc <= champion_auc:
        return False, (
            f"validation AUC {candidate_auc:.4f} does not beat the champion's {champion_auc:.4f}"
        )
    return True, f"validation AUC {candidate_auc:.4f} beats the champion's {champion_auc:.4f}"


def current_champion(client, model_name, alias):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def wait_until_ready(client, model_name, version, timeout=60):
    # registering takes a moment; the original lab used time.sleep(15)
    start = time.time()
    while time.time() - start < timeout:
        mv = client.get_model_version(model_name, version)
        if mv.status == "READY":
            return mv
        time.sleep(1)
    raise TimeoutError(f"{model_name} v{version} is not ready after {timeout}s")


def register_and_gate(run_id, model_uri, val_auc, params, description=""):
    reg = params["registry"]
    name, alias = reg["model_name"], reg["alias"]
    client = MlflowClient()

    mv = mlflow.register_model(model_uri, name)
    mv = wait_until_ready(client, name, mv.version)
    client.set_model_version_tag(name, mv.version, "val_auc", f"{val_auc:.4f}")
    if description:
        client.update_model_version(name, mv.version, description=description)

    champion = current_champion(client, name, alias)
    champion_auc = float(champion.tags["val_auc"]) if champion else None
    promote, reason = decide(val_auc, champion_auc, reg["min_val_auc"])

    client.set_model_version_tag(name, mv.version, "gate", "passed" if promote else "rejected")
    client.set_model_version_tag(name, mv.version, "gate_reason", reason)
    if promote:
        if champion:
            client.set_registered_model_alias(name, "previous_champion", champion.version)
            client.set_model_version_tag(name, champion.version, "status", "archived")
        client.set_registered_model_alias(name, alias, mv.version)
        client.set_model_version_tag(name, mv.version, "status", "champion")
    else:
        client.set_model_version_tag(name, mv.version, "status", "rejected")

    result = {
        "model": name,
        "version": int(mv.version),
        "run_id": run_id,
        "val_auc": round(val_auc, 4),
        "promoted": promote,
        "reason": reason,
        "champion_version": int(mv.version) if promote else (int(champion.version) if champion else None),
    }
    word = "PROMOTED to" if promote else "REJECTED, not"
    print(f"{name} v{mv.version} {word} @{alias}: {reason}")

    REPORTS.mkdir(exist_ok=True)
    log = REPORTS / "registry_log.json"
    history = json.loads(log.read_text()) if log.exists() else []
    history = [h for h in history if h["version"] != result["version"]] + [result]
    log.write_text(json.dumps(history, indent=2) + "\n")
    return result
