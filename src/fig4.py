r"""Fig 4: mean KS shift against the median PR-AUC drop, one point per direction.

Run from the project folder after e4_shift.py:
    python src\fig4.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

t = pd.read_csv("results/e4_shift.csv")
short = {"European day1 -> day2": "Eur d1→d2", "European day2 -> day1": "Eur d2→d1",
         "Sparkov 2019 -> 2020": "Spk 19→20", "Sparkov 2020 -> 2019": "Spk 20→19",
         "IEEE-CIS first -> second": "IEEE 1→2", "IEEE-CIS second -> first": "IEEE 2→1",
         "Lending Club early -> late": "LC early→late", "Lending Club late -> early": "LC late→early",
         "BankSim -> Sparkov": "BankSim→Sparkov", "Sparkov -> BankSim": "Sparkov→BankSim",
         "Lending Club -> Home Credit": "LC→Home Credit", "Home Credit -> Lending Club": "Home Credit→LC"}
style = {"E2": ("#1f77b4", "o", "Across time (E2)"), "E3": ("#d62728", "s", "Across datasets (E3)")}
credit = t.direction.str.contains("Lending Club|Home Credit")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for exp, (col, mk, lab) in style.items():
    for is_credit, face in [(False, col), (True, "white")]:
        p = t[(t.experiment == exp) & (credit == is_credit)]
        ax.scatter(p.mean_ks, p.median_drop, s=60, marker=mk, edgecolor=col,
                   facecolor=face, linewidth=1.5, zorder=3,
                   label=f"{lab}, {'credit' if is_credit else 'fraud'}")
cluster = {"Spk 19→20", "Spk 20→19", "IEEE 2→1", "LC early→late", "LC late→early"}
offsets = {"Eur d2→d1": (6, -12), "Home Credit→LC": (6, -12), "Sparkov→BankSim": (-6, 6)}
for _, r in t.iterrows():
    name = short[r.direction]
    if name in cluster:
        continue
    dx, dy = offsets.get(name, (6, 4))
    ax.annotate(name, (r.mean_ks, r.median_drop), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, ha="right" if dx < 0 else "left")
ax.annotate("Sparkov 2019↔2020, Lending Club early↔late,\nIEEE 2→1 (all across time)",
            (0.028, 0.012), xytext=(0.03, 0.2), fontsize=8,
            arrowprops=dict(arrowstyle="-", color="grey", lw=0.8))
ax.axhline(0, color="grey", lw=0.8, ls=":")
ax.set_xlabel("Mean Kolmogorov–Smirnov statistic (source training vs target test rows)")
ax.set_ylabel("Median PR-AUC drop over 20 models")
ax.set_xlim(-0.01, 0.36)
ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/fig4_e4_ks.png", dpi=300)
print("Saved results/fig4_e4_ks.png")