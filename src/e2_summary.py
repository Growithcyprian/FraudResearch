r"""E2 summary: Table 6 (European row), full results (S2 Table), tests and
a paired test-set bootstrap for the best model.

Run from the project folder after e2_time.py has finished:
    python src\e2_summary.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

from e1_conditions import FEATURES, TARGET, time_split
from e2_time import fit, periods

RUNS = "results/e2_runs.csv"
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
         "lgbm": "LightGBM", "mlp": "MLP"}
STRATS = {"none": "none", "weights": "class weights", "smote": "SMOTE",
          "under": "undersampling"}
N_BOOT = 1000


def seed_ci(values, n=10000, seed=0):
    """95% bootstrap CI of the mean over seeds."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def fmt(mean, ci):
    return f"{mean:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def per_seed(runs):
    """One row per model x strategy x seed with the four scores and drops."""
    key = ["model", "strategy", "seed"]
    get = lambda s, t: runs[(runs.source == s) & (runs.target == t)].set_index(key).pr_auc
    d = pd.DataFrame({
        "late_in": get("day2", "day2"),      # day 2 in-period
        "fwd": get("day1", "day2"),          # day 1 -> day 2
        "early_in": get("day1", "day1"),     # day 1 in-period
        "bwd": get("day2", "day1"),          # day 2 -> day 1
    }).reset_index()
    d["fwd_drop"] = d.late_in - d.fwd
    d["bwd_drop"] = d.early_in - d.bwd
    d["asym"] = d.fwd_drop - d.bwd_drop
    return d


def paired_bootstrap(model, strategy, seed=0):
    """Refit the four models and bootstrap the shared test rows."""
    splits = {k: time_split(v) for k, v in periods().items()}
    rng = np.random.default_rng(seed)
    rows = []
    for label, src, tgt in [("forward", "day1", "day2"), ("backward", "day2", "day1")]:
        test = splits[tgt][2]
        y = test[TARGET].to_numpy()
        s_tr = fit(model, strategy, seed, splits[src][0][FEATURES], splits[src][0][TARGET]) \
            .predict_proba(test[FEATURES])[:, 1]
        s_in = fit(model, strategy, seed, splits[tgt][0][FEATURES], splits[tgt][0][TARGET]) \
            .predict_proba(test[FEATURES])[:, 1]
        drops, ins, trs = [], [], []
        while len(drops) < N_BOOT:
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0:
                continue
            a = average_precision_score(y[i], s_in[i])
            b = average_precision_score(y[i], s_tr[i])
            ins.append(a); trs.append(b); drops.append(a - b)
        point_in = average_precision_score(y, s_in)
        point_tr = average_precision_score(y, s_tr)
        rows.append({
            "direction": label, "test_frauds": int(y.sum()),
            "in_period": f"{point_in:.3f} ({np.percentile(ins, 2.5):.3f} to {np.percentile(ins, 97.5):.3f})",
            "transfer": f"{point_tr:.3f} ({np.percentile(trs, 2.5):.3f} to {np.percentile(trs, 97.5):.3f})",
            "drop": f"{point_in - point_tr:.3f} ({np.percentile(drops, 2.5):.3f} to {np.percentile(drops, 97.5):.3f})",
            "share_drop_above_0": f"{np.mean(np.array(drops) > 0):.0%}",
        })
    return pd.DataFrame(rows)


def main():
    runs = pd.read_csv(RUNS)
    runs = runs.drop_duplicates(subset=["source", "target", "model", "strategy", "seed"], keep="last")
    d = per_seed(runs)
    print(f"Loaded {len(runs)} runs ({d.seed.nunique()} seeds)\n")

    # Full results: every model x strategy (S2 Table)
    full = []
    for (m, s), g in d.groupby(["model", "strategy"], sort=False):
        row = {"Model": NAMES[m], "Imbalance": STRATS[s]}
        for col, name in [("late_in", "Day 2 in-period"), ("fwd", "Day 1 -> day 2"),
                          ("early_in", "Day 1 in-period"), ("bwd", "Day 2 -> day 1"),
                          ("fwd_drop", "Forward drop"), ("bwd_drop", "Backward drop"),
                          ("asym", "Asymmetry")]:
            row[name] = fmt(g[col].mean(), seed_ci(g[col]))
        row["_in_mean"] = (g.late_in.mean() + g.early_in.mean()) / 2
        row["_m"], row["_s"] = m, s
        full.append(row)
    full = pd.DataFrame(full)
    pd.set_option("display.width", 250)
    print("S2 Table (E2). PR-AUC, mean over seeds (95% CI)")
    print(full.drop(columns=["_in_mean", "_m", "_s"]).to_string(index=False))

    # Best combination = highest mean in-period PR-AUC over both days
    best = full.loc[full._in_mean.idxmax()]
    g = d[(d.model == best._m) & (d.strategy == best._s)]
    table6 = pd.DataFrame([{
        "Dataset": "European (day 1 / day 2)",
        "Best model": f"{best.Model}, {best.Imbalance}",
        "Late in-period": f"{g.late_in.mean():.3f}",
        "Early -> late": f"{g.fwd.mean():.3f}",
        "Early in-period": f"{g.early_in.mean():.3f}",
        "Late -> early": f"{g.bwd.mean():.3f}",
        "Asymmetry": f"{g.asym.mean():.3f}",
    }])
    print("\nTable 6. PR-AUC across time (E2), best model")
    print(table6.to_string(index=False))

    # Drops over all 20 model x strategy combinations (seed means)
    combo = d.groupby(["model", "strategy"])[["fwd_drop", "bwd_drop", "asym"]].mean()
    tests = []
    for col, label in [("fwd_drop", "Forward drop (day 1 -> day 2)"),
                       ("bwd_drop", "Backward drop (day 2 -> day 1)"),
                       ("asym", "Asymmetry (forward - backward)")]:
        v = combo[col]
        tests.append({"Quantity": label, "Mean": round(v.mean(), 3),
                      "Median": round(v.median(), 3),
                      "Combinations > 0": f"{(v > 0).sum()}/{len(v)}",
                      "Wilcoxon p": wilcoxon(v).pvalue})
    tests = pd.DataFrame(tests)
    tests["Holm p"] = holm(tests["Wilcoxon p"])
    for c in ["Wilcoxon p", "Holm p"]:
        tests[c] = tests[c].map(lambda p: f"{p:.2g}")
    print("\nDrops over 20 model x imbalance combinations (seed means)")
    print(tests.to_string(index=False))

    strat = d.groupby("strategy")[["late_in", "early_in", "fwd", "bwd", "fwd_drop", "bwd_drop"]] \
        .median().rename(index=STRATS).round(3)
    print("\nMedian PR-AUC by imbalance strategy (all models and seeds)")
    print(strat.to_string())

    print(f"\nPaired test-set bootstrap ({N_BOOT} resamples) for "
          f"{best.Model}, {best.Imbalance}, seed 0 ...")
    boot = paired_bootstrap(best._m, best._s)
    print(boot.to_string(index=False))

    full.drop(columns=["_in_mean", "_m", "_s"]).to_csv("results/s2_e2.csv", index=False)
    table6.to_csv("results/table6_e2.csv", index=False)
    tests.to_csv("results/e2_tests.csv", index=False)
    strat.to_csv("results/e2_strategies.csv")
    boot.to_csv("results/e2_bootstrap.csv", index=False)
    print("\nSaved results/s2_e2.csv, table6_e2.csv, e2_tests.csv, "
          "e2_strategies.csv and e2_bootstrap.csv")


if __name__ == "__main__":
    main()