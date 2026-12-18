r"""E2: transfer across time on the European dataset (day 1 <-> day 2).

For each direction (source -> target):
  - transfer model: trained on the first 70% of the source day,
    threshold chosen on the next 10% of the source day;
  - in-period model: trained on the first 70% of the target day,
    threshold chosen on the next 10% of the target day;
  - both are scored on the SAME rows: the last 20% of the target day.
Duplicates (features + Class) are removed first, as in E1 condition L3.

Each model is combined with four imbalance strategies, applied to
training rows only: none, class weights, SMOTE and random undersampling.

Results are appended to results/e2_runs.csv after every run, so if the
window closes you can run the same command again and it continues where
it stopped.

Run from the project folder:
    python src\e2_time.py                      (all models, seeds 0-4)
    python src\e2_time.py --seeds 0            (one seed only)
    python src\e2_time.py --models lr xgb      (some models only)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             precision_recall_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from e1_conditions import FEATURES, TARGET, load, time_split

OUT = "results/e2_runs.csv"
DAY = 86400  # seconds; Time < 86400 is day 1
MODELS = ["lr", "rf", "xgb", "lgbm", "mlp"]
STRATEGIES = ["none", "weights", "smote", "under"]


def make_model(name, seed):
    if name == "lr":
        return LogisticRegression(max_iter=1000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                      n_jobs=-1, random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             tree_method="hist", n_jobs=-1, random_state=seed)
    if name == "lgbm":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05,
                              n_jobs=-1, random_state=seed, verbose=-1)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                             max_iter=50, random_state=seed)
    raise ValueError(name)


def fit(name, strategy, seed, X, y):
    steps = [("scale", StandardScaler())]
    if strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=seed)))
    elif strategy == "under":
        steps.append(("sampler", RandomUnderSampler(random_state=seed)))
    steps.append(("clf", make_model(name, seed)))
    pipe = Pipeline(steps)
    if strategy == "weights":
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def best_threshold(y, s):
    """Threshold with the highest F1 on validation rows."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return t[np.argmax(f1)]


def score(pipe, val, test):
    thr = best_threshold(val[TARGET], pipe.predict_proba(val[FEATURES])[:, 1])
    s = pipe.predict_proba(test[FEATURES])[:, 1]
    y = test[TARGET].to_numpy()
    pred = (s >= thr).astype(int)
    return {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


def periods():
    df = load().drop_duplicates(subset=FEATURES + [TARGET])
    day1 = df[df["Time"] < DAY]
    day2 = df[df["Time"] >= DAY]
    return {"day1": day1, "day2": day2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()

    data = periods()
    splits = {k: time_split(v) for k, v in data.items()}
    for k, (tr, va, te) in splits.items():
        print(f"{k}: train {len(tr):,} ({tr[TARGET].sum()} frauds), "
              f"val {len(va):,} ({va[TARGET].sum()}), "
              f"test {len(te):,} ({te[TARGET].sum()})")

    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.source, old.target, old.model, old.strategy, old.seed))

    directions = [("day1", "day2"), ("day2", "day1"),   # transfer
                  ("day1", "day1"), ("day2", "day2")]   # in-period
    for seed in args.seeds:
        for model in args.models:
            for strat in args.strategies:
                for src, tgt in directions:
                    key = (src, tgt, model, strat, seed)
                    if key in done:
                        continue
                    t0 = time.time()
                    s_tr, s_va, _ = splits[src]
                    test = splits[tgt][2]
                    pipe = fit(model, strat, seed, s_tr[FEATURES], s_tr[TARGET])
                    row = {"source": src, "target": tgt, "model": model,
                           "strategy": strat, "seed": seed,
                           **score(pipe, s_va, test),
                           "seconds": round(time.time() - t0, 1)}
                    pd.DataFrame([row]).to_csv(
                        OUT, mode="a", index=False,
                        header=not os.path.exists(OUT))
                    kind = "in-period" if src == tgt else "transfer "
                    print(f"seed {seed} {model:<5}{strat:<8}{kind} {src}->{tgt}  "
                          f"PR-AUC {row['pr_auc']:.3f}  ({row['seconds']}s)",
                          flush=True)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()