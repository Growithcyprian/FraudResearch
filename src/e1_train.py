r"""E1: train models under L0-L3 and save the scores.

Run from the project folder:
    python src\e1_train.py --models lr                      (quick test)
    python src\e1_train.py --models baker --seeds 0         (Baker et al. voting ensemble)
    python src\e1_train.py --models du lstm --seeds 0 --save-preds (Du et al. and Sulaiman et al.)
    python src\e1_train.py --seeds 0 --save-preds           (seed 0 again, saving test predictions)
    python src\e1_train.py --models lr xgb --shuffle-labels (negative control)
Scores go to results\e1_runs.csv (results\e1_control_runs.csv for the control).
Test predictions go to results\preds\ (not uploaded to GitHub).
"""
import torch  # load PyTorch first: avoids a DLL clash on Windows
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from e1_conditions import FEATURES, TARGET, load, make_condition

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*converge.*")


class VoteShare(BaseEstimator, ClassifierMixin):
    """Baker et al. [5]: hard majority vote of seven classifiers.

    The share of the seven votes that say 'fraud' is the score, so that
    PR-AUC can be computed; a share above 0.5 is the majority vote.
    """

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        s = self.seed
        self.models_ = [
            BaggingClassifier(n_jobs=-1, random_state=s),
            DecisionTreeClassifier(random_state=s),
            RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=s),
            AdaBoostClassifier(random_state=s),
            LogisticRegression(max_iter=1000),
            GaussianNB(),
            LinearSVC(max_iter=2000, random_state=s),  # linear SVM, as in the Methods
        ]
        for m in self.models_:
            m.fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        votes = np.mean([m.predict(X) for m in self.models_], axis=0)
        return np.column_stack([1 - votes, votes])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def make_model(name, seed):
    """Model settings are fixed, not tuned."""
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
    if name == "baker":
        return VoteShare(seed=seed)
    if name in ("du", "lstm"):
        from e1_neural import make_neural  # needs PyTorch
        return make_neural(name, seed)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, condition, seed):
    """L0 is already oversampled, so it gets no SMOTE step.
    In L1-L3, SMOTE runs inside the pipeline, so it only ever sees training rows."""
    steps = []
    if condition != "L0":
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("scale", StandardScaler()))
    if model_name == "baker":
        steps.append(("pca", PCA(n_components=25, random_state=seed)))  # 25 components, as in [5]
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
    parser.add_argument("--save-preds", action="store_true",
                        help="save test labels and scores for the test-set bootstrap")
    parser.add_argument("--shuffle-labels", action="store_true",
                        help="negative control: permute the labels at random first")
    args = parser.parse_args()

    os.makedirs("results/preds", exist_ok=True)
    out = "results/e1_control_runs.csv" if args.shuffle_labels else "results/e1_runs.csv"
    base = load()

    for seed in args.seeds:
        df = base
        if args.shuffle_labels:
            df = base.copy()
            df[TARGET] = np.random.default_rng(seed).permutation(df[TARGET].to_numpy())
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
                y_test = test[TARGET].to_numpy()
                row = {"condition": cond, "model": name, "seed": seed,
                       "threshold": threshold}
                row.update(evaluate(y_test, scores, threshold))
                row["seconds"] = round(time.time() - start, 1)

                pd.DataFrame([row]).to_csv(
                    out, mode="a", index=False, header=not os.path.exists(out)
                )
                if args.save_preds and not args.shuffle_labels:
                    np.savez_compressed(
                        f"results/preds/e1_{cond}_{name}_s{seed}.npz",
                        y=y_test.astype(np.int8), score=scores,
                        threshold=threshold,
                    )
                print(
                    f"seed {seed} | {cond} | {name:<5} | PR-AUC {row['pr_auc']:.3f} | "
                    f"accuracy {row['accuracy']:.4f} | recall@1%FPR "
                    f"{row['recall_at_1pct_fpr']:.3f} | {row['seconds']}s"
                )

    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()