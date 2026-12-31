r"""E5 summary: Table 8 (share of the F1 gap recovered by each fix).

Share = (F1 after fix - cross F1) / (in-domain F1 - cross F1), from the
means over seeds; gaps under 0.02 are not reported. PR-AUC for every fix is
saved for S2 Table.

Run from the project folder after e5_fixes.py:
    python src\e5_summary.py
"""
import pandas as pd

FIXES = [("threshold", "Threshold re-tuned on 1% target labels"),
         ("retrain_1", "Retrain with 1% target labels"),
         ("retrain_5", "Retrain with 5% target labels"),
         ("retrain_10", "Retrain with 10% target labels"),
         ("importance", "Importance weighting"),
         ("quantile", "Quantile normalisation")]
ORDER = ["BankSim -> Sparkov", "Sparkov -> BankSim",
         "Lending Club -> Home Credit", "Home Credit -> Lending Club"]


def main():
    r = pd.read_csv("results/e5_runs.csv").drop_duplicates(["direction", "fix", "seed"], keep="last")
    print(f"Loaded {len(r)} rows; seeds per direction: "
          f"{r.groupby('direction').seed.nunique().to_dict()}\n")
    m = r.groupby(["direction", "fix"])[["f1", "pr_auc"]].mean().unstack("direction")
    f1, pr = m["f1"], m["pr_auc"]
    dirs = [d for d in ORDER if d in f1.columns]

    gap = f1.loc["in_domain", dirs] - f1.loc["cross", dirs]
    rows = [{"Fix": "Gap (in-domain F1 - cross F1)",
             **{d: f"{gap[d]:.3f}" for d in dirs}}]
    for fix, name in FIXES:
        row = {"Fix": name}
        for d in dirs:
            if gap[d] < 0.02:
                row[d] = "n/r"
            else:
                row[d] = f"{100 * (f1.loc[fix, d] - f1.loc['cross', d]) / gap[d]:.0f}%"
        rows.append(row)
    table8 = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    print("Mean F1 on the target test rows")
    print(f1.loc[["cross", "in_domain"] + [f for f, _ in FIXES], dirs].round(3).to_string())
    print("\nMean PR-AUC on the target test rows")
    print(pr.loc[["cross", "in_domain"] + [f for f, _ in FIXES], dirs].round(3).to_string())
    print("\nTable 8. Share of the cross-dataset F1 gap recovered by each fix (n/r: gap < 0.02)")
    print(table8.to_string(index=False))

    table8.to_csv("results/table8_e5.csv", index=False)
    pd.concat({"F1": f1[dirs], "PR-AUC": pr[dirs]}).round(4).to_csv("results/s2_e5.csv")
    print("\nSaved results/table8_e5.csv and results/s2_e5.csv")


if __name__ == "__main__":
    main()