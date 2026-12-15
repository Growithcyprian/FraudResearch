r"""E1: 95% confidence intervals from 1,000 bootstrap resamples of the test set.

Needs the files saved by:  python src\e1_train.py --seeds 0 --save-preds
Run from the project folder:
    python src\e1_bootstrap.py
Writes results\e1_bootstrap.csv (goes into S2 Table).
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

N_BOOT = 1000


def boot_ci(y, s, n_boot=N_BOOT, seed=0):
    """PR-AUC and its 95% interval over resamples of the test rows."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:  # a resample with no frauds has no PR-AUC
            continue
        stats.append(average_precision_score(y[idx], s[idx]))
    return average_precision_score(y, s), *np.percentile(stats, [2.5, 97.5])


def main():
    rows = []
    files = sorted(glob.glob("results/preds/e1_*_s*.npz"))
    for i, path in enumerate(files, 1):
        cond, model, seed = re.match(
            r"e1_(L\d)_(\w+)_s(\d+)\.npz", os.path.basename(path)
        ).groups()
        d = np.load(path)
        pr, lo, hi = boot_ci(d["y"], d["score"])
        rows.append({"condition": cond, "model": model, "seed": int(seed),
                     "test_frauds": int(d["y"].sum()), "pr_auc": round(pr, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
        print(f"[{i}/{len(files)}] {cond} {model:<5} seed {seed}: "
              f"PR-AUC {pr:.3f} (95% CI {lo:.3f}-{hi:.3f})")
    out = pd.DataFrame(rows).sort_values(["model", "condition", "seed"])
    out.to_csv("results/e1_bootstrap.csv", index=False)
    print("\nSaved results/e1_bootstrap.csv")


if __name__ == "__main__":
    main()