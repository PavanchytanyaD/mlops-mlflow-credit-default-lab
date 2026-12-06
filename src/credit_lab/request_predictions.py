"""Step 17: send clients to the served model and compare with the batch results.

Start the server first (step 16):

    mlflow models serve -m models:/credit_default@champion --env-manager local -h 0.0.0.0 -p 5001

then:

    python -m credit_lab.request_predictions --rows 20
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import requests

from credit_lab.config import OUTPUTS


def payload(df):
    return {"dataframe_split": df.to_dict(orient="split")}


def wait_for_server(base_url, timeout=120):
    start = time.time()
    while time.time() - start < timeout:
        try:
            if requests.get(f"{base_url}/ping", timeout=2).status_code == 200:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5001")
    ap.add_argument("--rows", type=int, default=20)
    args = ap.parse_args()

    if not wait_for_server(args.url):
        print(f"FAIL: no server at {args.url}")
        sys.exit(1)

    batch = pd.read_csv(OUTPUTS / "new_clients.csv").head(args.rows)
    expected = pd.read_csv(OUTPUTS / "batch_predictions.csv").head(args.rows)

    response = requests.post(f"{args.url}/invocations", json=payload(batch.drop(columns=["client_row"])), timeout=30)
    response.raise_for_status()
    served = np.asarray(response.json()["predictions"], dtype=float)

    result = expected[["client_row"]].assign(served=served, batch=expected["default_probability"])
    print(result.to_string(index=False))
    if not np.allclose(served, expected["default_probability"], atol=1e-6):
        print("FAIL: served predictions differ from the batch predictions")
        sys.exit(1)
    print(f"\nOK: {len(served)} served predictions match the batch predictions")


if __name__ == "__main__":
    main()
