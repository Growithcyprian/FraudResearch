r"""E1 part 1: build the four leakage conditions (L0-L3) on the European dataset.

Run from the project folder:
    python src\e1_conditions.py
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

PATH = "data/european/creditcard.csv"
# Time is used only to put rows in order, not as a model feature,
# so that all four conditions use exactly the same features.
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"


def load():
    """Read the data and sort it by time."""
    df = pd.read_csv(PATH)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def random_split(df, seed):
    """Stratified random split: 70% train, 10% validation, 20% test."""
    train, rest = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=2 / 3, stratify=rest[TARGET], random_state=seed
    )
    return train, val, test


def time_split(df):
    """Earliest 70% train, next 10% validation, last 20% test."""
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.80)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def make_condition(df, condition, seed=0):
    """Return (train, val, test) for condition L0, L1, L2 or L3.

    L0: SMOTE on the whole dataset, then a random split (leaky).
    L1: random split; SMOTE is applied later to the training rows only.
    L2: time-ordered split.
    L3: time-ordered split after removing exact duplicate records.
    """
    if condition == "L0":
        X, y = SMOTE(random_state=seed).fit_resample(df[FEATURES], df[TARGET])
        data = X.copy()
        data[TARGET] = np.asarray(y)
        # SMOTE puts the original rows first and the synthetic ones after them.
        data["synthetic"] = np.arange(len(data)) >= len(df)
        return random_split(data, seed)
    if condition == "L1":
        return random_split(df, seed)
    if condition == "L2":
        return time_split(df)
    if condition == "L3":
        return time_split(df.drop_duplicates(subset=FEATURES + [TARGET]))
    raise ValueError(f"Unknown condition: {condition}")


def seen_in_train(train, test):
    """How many test rows have an exact feature copy in the training set."""
    keys = train[FEATURES].drop_duplicates()
    return len(test[FEATURES].merge(keys, on=FEATURES, how="inner"))


if __name__ == "__main__":
    df = load()
    header = (
        f"{'Cond':<5}{'Train':>10}{'Val':>9}{'Test':>9}"
        f"{'Test frauds':>13}{'Synthetic in test':>19}{'Test rows seen in train':>25}"
    )
    print(header)
    print("-" * len(header))
    for cond in ["L0", "L1", "L2", "L3"]:
        train, val, test = make_condition(df, cond, seed=0)
        synth = int(test["synthetic"].sum()) if "synthetic" in test else 0
        print(
            f"{cond:<5}{len(train):>10,}{len(val):>9,}{len(test):>9,}"
            f"{int(test[TARGET].sum()):>13,}{synth:>19,}{seen_in_train(train, test):>25,}"
        )