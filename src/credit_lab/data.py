"""Steps 1-8: load, clean and split the credit card data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_lab.config import ROOT

TARGET = "default"

# PAY_0 is the September repayment status and PAY_2..PAY_6 are August..April.
# The dataset skips PAY_1, so rename them to pay_1..pay_6 to line up with bill_amt1..6.
RENAME = {
    "PAY_0": "pay_1",
    "default payment next month": TARGET,
}

# EDUCATION: 1 graduate school, 2 university, 3 high school, 4 others.
# 0, 5 and 6 are not described in the dataset documentation, so they go to "others".
EDUCATION_OTHER = {0: 4, 5: 4, 6: 4}
# MARRIAGE: 1 married, 2 single, 3 others. 0 is not described, so it goes to "others".
MARRIAGE_OTHER = {0: 3}


def load_raw(path):
    return pd.read_csv(path)


def preprocess(raw):
    df = raw.drop(columns=["ID"]).rename(columns=RENAME)
    df.columns = [c.lower() for c in df.columns]

    df["education"] = df["education"].replace(EDUCATION_OTHER)
    df["marriage"] = df["marriage"].replace(MARRIAGE_OTHER)

    # indicator variable, like is_red in the wine lab: SEX is 1 = male, 2 = female
    df["is_male"] = (df["sex"] == 1).astype(int)
    df = df.drop(columns=["sex"])

    # a few clients have exactly the same record; keep one so the same row
    # cannot end up in both train and test
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def features(df):
    return [c for c in df.columns if c != TARGET]


def split(df, train_size=0.6, random_state=123):
    """60/20/20 train/validation/test split, stratified so each part has the same default rate."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_rem, y_train, y_rem = train_test_split(
        X, y, train_size=train_size, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rem, y_rem, test_size=0.5, random_state=random_state, stratify=y_rem
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_splits(params):
    df = preprocess(load_raw(ROOT / params["data"]["raw_path"]))
    return split(df, params["data"]["train_size"], params["data"]["random_state"])
