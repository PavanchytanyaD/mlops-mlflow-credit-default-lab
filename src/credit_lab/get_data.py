"""Download the UCI "Default of Credit Card Clients" dataset and save it as a CSV.

    python -m credit_lab.get_data                 # download from UCI
    python -m credit_lab.get_data --source x.xls  # use a local copy of the .xls file
"""
import argparse
import io
import time
import warnings
import zipfile
from pathlib import Path

import pandas as pd
import requests

from credit_lab.config import ROOT

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
XLS_NAME = "default of credit card clients.xls"


def download(url=UCI_URL, tries=5):
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                return z.read(XLS_NAME)
        except (requests.RequestException, KeyError, zipfile.BadZipFile) as e:
            if attempt == tries:
                raise
            print(f"download failed ({e}), retrying in {5 * attempt}s")
            time.sleep(5 * attempt)


def read_xls(content_or_path):
    src = io.BytesIO(content_or_path) if isinstance(content_or_path, bytes) else content_or_path
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # the first row of the sheet is X1..X23 labels, the real column names are on row 2
        return pd.read_excel(src, header=1, engine="xlrd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="local path to the .xls file instead of downloading it")
    ap.add_argument("--out", default=str(ROOT / "data" / "credit_default.csv"))
    args = ap.parse_args()

    raw = read_xls(Path(args.source) if args.source else download())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out, index=False)
    print(f"saved {len(raw)} rows, {raw.shape[1]} columns to {args.out}")


if __name__ == "__main__":
    main()
