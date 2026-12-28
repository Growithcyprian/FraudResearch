r"""E3 summary: Table 7 rows, full results and chance levels for one pair.

For each direction the model is the combination of model and imbalance
strategy with the best harmonised in-domain PR-AUC on the SOURCE, i.e. the
model a practitioner would pick before seeing the target. The same
combination is used for every column of that row:
  full-feature in-domain   trained and tested on the target, all features
  harmonised in-domain     trained and tested on the target, shared features
  cross-dataset            trained on the source, tested on the target
  harmonisation loss = full - harmonised;  shift loss = harmonised - cross
Chance level for PR-AUC is the positive rate of the target test set.

Run from the project folder:
    python src\e3_summary.py --pair fraud
    python src\e3_summary.py --pair credit
"""
import argparse

import numpy as np
import pandas as pd

from e2_summary import NAMES, STRATS, seed_ci

PAIRS = {"fraud": ("banksim", "sparkov", "results/e3_fraud_runs.csv"),
         "credit": ("lendingclub", "homecredit", "results/e3_credit_runs.csv")}
LABEL = {"banksim": "BankSim", "sparkov": "Sparkov",
         "lendingclub": "Lending Club", "homecredit": "Home Credit"}


def test_rates(pair):
    """Positive rate of each test set (= PR-AUC of a random score)."""
    if pair == "fraud":
        import e3_fraud as m
        data = {"banksim": m.load_banksim(), "sparkov": m.load_sparkov()}
        return {k: m.time_split(v)[2][m.TARGET].mean() for k, v in data.items()}
    import e3_credit as m
    return {"lendingclub": m.prepare(m.load_lendingclub)[2][m.TARGET].mean(),
            "homecredit": m.prepare(m.load_homecredit)[2][m.TARGET].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=list(PAIRS), required=True)
    args = ap.parse_args()
    a, b, runs_file = PAIRS[args.pair]
    runs = pd.read_csv(runs_file).drop_duplicates(
        ["source", "target", "features", "model", "strategy", "seed"], keep="last")
    print(f"Loaded {len(runs)} rows ({runs.seed.nunique()} seeds)\n")

    key = ["model", "strategy", "seed"]
    get = lambda f, s, t: runs[(runs.features == f) & (runs.source == s)
                               & (runs.target == t)].set_index(key).pr_auc

    rates = test_rates(args.pair)
    print("Chance level (positive rate of each test set): "
          + ", ".join(f"{LABEL[k]} {v:.4f}" for k, v in rates.items()) + "\n")

    rows, detail = [], []
    for src, tgt in [(a, b), (b, a)]:
        d = pd.DataFrame({
            "full_in": get("full", tgt, tgt), "harm_in": get("harmonised", tgt, tgt),
            "cross": get("harmonised", src, tgt), "src_in": get("harmonised", src, src),
        }).reset_index()
        d["harm_loss"] = d.full_in - d.harm_in
        d["shift_loss"] = d.harm_in - d.cross
        means = d.groupby(["model", "strategy"]).mean(numeric_only=True)
        m, s = means.src_in.idxmax()
        g = d[(d.model == m) & (d.strategy == s)]
        rows.append({
            "Source -> target": f"{LABEL[src]} -> {LABEL[tgt]}",
            "Model": f"{NAMES[m]}, {STRATS[s]}",
            **{name: f"{g[c].mean():.3f}" for c, name in
               [("full_in", "Full-feature in-domain"), ("harm_in", "Harmonised in-domain"),
                ("cross", "Cross-dataset"), ("harm_loss", "Harmonisation loss"),
                ("shift_loss", "Shift loss")]},
            "Cross 95% CI": "{:.3f} to {:.3f}".format(*seed_ci(g.cross)),
            "Cross / chance": f"{g.cross.mean() / rates[tgt]:.1f}x",
        })
        bm, bs = means.cross.idxmax()
        print(f"{LABEL[src]} -> {LABEL[tgt]}: median over 20 combinations: "
              f"harmonised in-domain {means.harm_in.median():.3f}, cross {means.cross.median():.3f}, "
              f"shift loss {means.shift_loss.median():.3f}; "
              f"combinations with cross below 2x chance: {(means.cross < 2 * rates[tgt]).sum()}/20; "
              f"best cross: {NAMES[bm]}, {STRATS[bs]} = {means.cross.max():.3f}")
        means = means.reset_index().assign(direction=f"{LABEL[src]} -> {LABEL[tgt]}")
        detail.append(means)

    table7 = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nTable 7. Cross-dataset transfer (E3), PR-AUC, mean over seeds")
    print(table7.to_string(index=False))

    full = pd.concat(detail)
    full["model"] = full.model.map(NAMES)
    full["strategy"] = full.strategy.map(STRATS)
    print("\nAll combinations (seed means)")
    print(full[["direction", "model", "strategy", "src_in", "harm_in", "cross",
                "full_in", "harm_loss", "shift_loss"]].round(3).to_string(index=False))
    table7.to_csv(f"results/table7_e3_{args.pair}.csv", index=False)
    full.round(4).to_csv(f"results/s2_e3_{args.pair}.csv", index=False)
    print(f"\nSaved results/table7_e3_{args.pair}.csv and results/s2_e3_{args.pair}.csv")


if __name__ == "__main__":
    main()