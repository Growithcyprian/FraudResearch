r"""Fig 3: cross-dataset transfer matrices (median PR-AUC over the 20
combinations of model and imbalance strategy, harmonised features).

Rows are the training dataset, columns the test dataset; diagonal cells are
in-domain scores. The chance level (the positive rate of each test set) is
printed under each column name.

Run from the project folder after e3_fraud.py and e3_credit.py:
    python src\fig3.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAIRS = [("Fraud", "results/e3_fraud_runs.csv", ["banksim", "sparkov"], ["BankSim", "Sparkov"],
          [0.0108, 0.0036]),
         ("Credit risk", "results/e3_credit_runs.csv", ["lendingclub", "homecredit"],
          ["Lending Club", "Home Credit"], [0.1472, 0.0835])]


def matrix(runs_file, keys):
    r = pd.read_csv(runs_file)
    h = r[r.features == "harmonised"]
    per_combo = h.groupby(["source", "target", "model", "strategy"]).pr_auc.mean()
    med = per_combo.groupby(["source", "target"]).median()
    return np.array([[med[(s, t)] for t in keys] for s in keys])


def draw(mats):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.55})
    for ax, (title, m, names, chance) in zip(axes, mats):
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=12,
                        color="white" if m[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], [f"{n}\n(chance {c:.3f})" for n, c in zip(names, chance)])
        ax.set_yticks([0, 1], names)
        ax.set_xlabel("Tested on")
        ax.set_ylabel("Trained on")
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Median PR-AUC")
    fig.savefig("results/fig3_e3.png", dpi=300, bbox_inches="tight")
    print("Saved results/fig3_e3.png")


if __name__ == "__main__":
    draw([(title, matrix(f, keys), names, chance) for title, f, keys, names, chance in PAIRS])