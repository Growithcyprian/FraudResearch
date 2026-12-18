r"""E1 part 3: summarise results/e1_runs.csv into Table 5, statistical tests and Fig 2.

Run from the project folder:
    python src\e1_summary.py
Writes:
    results\table5_e1.csv      Table 5 (PR-AUC by model and condition, with 95% CIs)
    results\e1_tests.csv       Wilcoxon tests for each leakage step
    results\fig2_e1.png        Fig 2
"""
import matplotlib

matplotlib.use("Agg")  # save figures to file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RUNS = "results/e1_runs.csv"
CONDITIONS = ["L0", "L1", "L2", "L3"]
BASELINES = ["lr", "rf", "xgb", "lgbm", "mlp"]
MODELS = BASELINES + ["baker", "du", "lstm"]
NAMES = {
    "lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
    "lgbm": "LightGBM", "mlp": "MLP", "baker": "Voting ensemble [5]",
    "du": "Autoencoder + LightGBM [7]", "lstm": "LSTM [6]",}
STEPS = [("L0", "L1", "Resampling order"), ("L1", "L2", "Time order"),
         ("L2", "L3", "Duplicates"), ("L0", "L3", "All leaks")]


def seed_ci(values, n_boot=10000, seed=0):
    """Mean and 95% bootstrap interval of the mean across seeds."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values))).mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def holm(pvalues):
    """Holm correction for several tests."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def main():
    runs = pd.read_csv(RUNS).drop_duplicates(["condition", "model", "seed"], keep="last")
    n_seeds = runs["seed"].nunique()
    print(f"Loaded {len(runs)} runs ({n_seeds} seeds)\n")
    present = set(runs["model"])
    models = [m for m in MODELS if m in present]  # skip models not run yet

    # ---- Table 5 -------------------------------------------------------
    rows = []
    for m in models:
        row = {"Model": NAMES[m]}
        sub = runs[runs["model"] == m]
        for c in CONDITIONS:
            mean, lo, hi = seed_ci(sub.loc[sub["condition"] == c, "pr_auc"])
            row[c] = f"{mean:.3f} ({lo:.3f}-{hi:.3f})"
        wide = sub.pivot(index="seed", columns="condition", values="pr_auc")
        mean, lo, hi = seed_ci(wide["L0"] - wide["L3"])
        row["Inflation"] = f"{mean:.3f} ({lo:.3f}-{hi:.3f})"
        row["Median L3"] = f"{wide['L3'].median():.3f}"
        for c in ["L0", "L3"]:
            row[f"Accuracy {c}"] = f"{sub.loc[sub['condition'] == c, 'accuracy'].mean():.4f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv("results/table5_e1.csv", index=False)
    print("Table 5. PR-AUC, mean over seeds (95% CI)")
    print(table.to_string(index=False), "\n")

    # ---- Wilcoxon tests for each leakage step --------------------------
    # Tests use the five baselines only (25 model-seed pairs), as in the Methods.
    base = runs[runs["model"].isin(BASELINES)]
    wide = base.pivot_table(index=["model", "seed"], columns="condition", values="pr_auc")
    tests = []
    for a, b, label in STEPS:
        diff = wide[a] - wide[b]
        stat, p = wilcoxon(wide[a], wide[b])
        tests.append({
            "Step": f"{a} -> {b}", "Leak removed": label,
            "Mean drop": round(diff.mean(), 3), "Median drop": round(diff.median(), 3),
            "Runs that dropped": f"{int((diff > 0).sum())}/{len(diff)}",
            "Wilcoxon p": p,
        })
    tests = pd.DataFrame(tests)
    tests["Holm p"] = holm(tests["Wilcoxon p"])
    total = tests.loc[tests["Step"] == "L0 -> L3", "Mean drop"].iloc[0]
    tests["Share of total"] = (tests["Mean drop"] / total * 100).round(0).astype(int).astype(str) + "%"
    tests.loc[tests["Step"] == "L0 -> L3", "Share of total"] = "100%"
    tests.to_csv("results/e1_tests.csv", index=False)
    print("Paired Wilcoxon tests on PR-AUC (pairs = model x seed)")
    with pd.option_context("display.float_format", "{:.2g}".format):
        print(tests.to_string(index=False), "\n")

    # ---- Fig 2 ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    width = 0.2
    x = np.arange(len(models))
    colours = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]
    for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC"),
                              (axes[1], "accuracy", "Accuracy")]:
        for k, c in enumerate(CONDITIONS):
            means, errs = [], [[], []]
            for m in models:
                vals = runs.loc[(runs["model"] == m) & (runs["condition"] == c), metric]
                mean, lo, hi = seed_ci(vals)
                means.append(mean)
                errs[0].append(mean - lo)
                errs[1].append(hi - mean)
            ax.bar(x + (k - 1.5) * width, means, width, yerr=errs,
                   capsize=2, label=c, color=colours[k])
        ax.set_xticks(x, [NAMES[m] for m in models], rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(title)
        ax.set_ylim(0.5 if metric == "pr_auc" else 0.95, 1.005)
    axes[0].set_ylabel("Score on the test set")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Condition", loc="upper center",
               ncol=4, bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.suptitle("Leakage inflation on the European dataset (mean over seeds, 95% CI)")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig("results/fig2_e1.png", dpi=300)
    print("Saved results/table5_e1.csv, results/e1_tests.csv and results/fig2_e1.png")


if __name__ == "__main__":
    main()