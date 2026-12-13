r"""E1 part 2: train the baseline models under L0-L3 and save the scores.

Run from the project folder:
    python src\e1_train.py --models lr            (quick test, about 1 minute)
    python src\e1_train.py                        (all five models, seed 0)
    python src\e1_train.py --seeds 0 1 2 3 4      (all seeds, for the paper)
Results are added to results\e1_runs.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from e1_conditions import FEATURES, TARGET, load, make_condition

OUT = "results/e1_runs.csv"


def make_model(name, seed):
    """The five baseline classifiers. Settings are fixed, not tuned."""
    if name == "lr":
        return LogisticRegression(max_iter=1000)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            tree_method="hist", n_jobs=-1, random_state=seed,
        )
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, n_jobs=-1,
            random_state=seed, verbose=-1,
        )
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True,
            max_iter=50, random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, condition, seed):
    """L0 is already oversampled, so it gets no SMOTE step.
    In L1-L3, SMOTE runs inside the pipeline, so it only ever sees training rows."""
    steps = []
    if condition != "L0":
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("scale", StandardScaler()))
    steps.append(("model", make_model(model_name, seed)))
    return Pipeline(steps)


def best_threshold(y_true, scores):
    """Threshold that gives the highest F1 on the validation set."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_at_fpr(y_true, scores, max_fpr=0.01):
    """Share of frauds caught when at most 1% of normal transactions are flagged."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= max_fpr].max())


def evaluate(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, scores),
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "brier": brier_score_loss(y_true, scores),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["lr", "rf", "xgb", "lgbm", "mlp"])
    parser.add_argument("--conditions", nargs="+", default=["L0", "L1", "L2", "L3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    df = load()

    for seed in args.seeds:
        for cond in args.conditions:
            train, val, test = make_condition(df, cond, seed=seed)
            for name in args.models:
                start = time.time()
                pipe = build_pipeline(name, cond, seed)
                pipe.fit(train[FEATURES], train[TARGET])

                threshold = best_threshold(
                    val[TARGET], pipe.predict_proba(val[FEATURES])[:, 1]
                )
                scores = pipe.predict_proba(test[FEATURES])[:, 1]
                row = {"condition": cond, "model": name, "seed": seed,
                       "threshold": threshold}
                row.update(evaluate(test[TARGET].to_numpy(), scores, threshold))
                row["seconds"] = round(time.time() - start, 1)

                pd.DataFrame([row]).to_csv(
                    OUT, mode="a", index=False, header=not os.path.exists(OUT)
                )
                print(
                    f"seed {seed} | {cond} | {name:<4} | PR-AUC {row['pr_auc']:.3f} | "
                    f"accuracy {row['accuracy']:.4f} | recall@1%FPR "
                    f"{row['recall_at_1pct_fpr']:.3f} | {row['seconds']}s"
                )

    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()