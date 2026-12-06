import pandas as pd
import pytest

from credit_lab.data import TARGET, features, preprocess, split


def raw_frame(n=200):
    rows = []
    for i in range(n):
        rows.append({
            "ID": i + 1,
            "LIMIT_BAL": 10000 * (i % 20 + 1),
            "SEX": 1 if i % 3 else 2,
            "EDUCATION": [0, 1, 2, 3, 4, 5, 6][i % 7],
            "MARRIAGE": [0, 1, 2, 3][i % 4],
            "AGE": 21 + i % 40,
            "PAY_0": i % 4 - 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": i % 2,
            **{f"BILL_AMT{k}": 1000 * k + i for k in range(1, 7)},
            **{f"PAY_AMT{k}": 100 * k + i for k in range(1, 7)},
            "default payment next month": int(i % 5 == 0),
        })
    return pd.DataFrame(rows)


def test_columns_are_renamed():
    df = preprocess(raw_frame())
    assert "pay_1" in df.columns and "PAY_0" not in df.columns
    assert TARGET in df.columns
    assert "id" not in df.columns and "ID" not in df.columns
    assert all(c == c.lower() for c in df.columns)


def test_undocumented_codes_go_to_others():
    df = preprocess(raw_frame())
    assert set(df["education"].unique()) <= {1, 2, 3, 4}
    assert set(df["marriage"].unique()) <= {1, 2, 3}


def test_sex_becomes_indicator():
    raw = raw_frame()
    df = preprocess(raw)
    assert "sex" not in df.columns
    assert df["is_male"].sum() == (raw["SEX"] == 1).sum()


def test_duplicates_are_dropped():
    raw = raw_frame()
    dup = raw.iloc[[0]].copy()
    dup["ID"] = 999  # same client record under a different id
    df = preprocess(pd.concat([raw, dup]))
    assert len(df) == len(raw)


def test_split_sizes_and_no_overlap():
    df = preprocess(raw_frame(500))
    X_train, X_val, X_test, y_train, y_val, y_test = split(df, 0.6, 123)
    assert len(X_train) == 300 and len(X_val) == 100 and len(X_test) == 100
    assert not set(X_train.index) & set(X_val.index)
    assert not set(X_val.index) & set(X_test.index)
    assert TARGET not in X_train.columns
    assert list(X_train.columns) == features(df)


def test_split_is_stratified():
    df = preprocess(raw_frame(500))
    *_, y_train, y_val, y_test = split(df, 0.6, 123)
    rate = df[TARGET].mean()
    for y in (y_train, y_val, y_test):
        assert y.mean() == pytest.approx(rate, abs=0.01)
