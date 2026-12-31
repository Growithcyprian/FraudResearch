r"""E4: does measured shift predict the performance drop?

For every source -> target direction of E2 (time) and E3 (datasets), the
script compares the source TRAINING rows with the target TEST rows (the two
sets a transferred model actually meets) on the features that experiment
used, and computes four shift measures:
  mean KS     Kolmogorov-Smirnov statistic per feature, averaged
  mean PSI    population stability index per feature (10 bins at the source
              deciles), averaged
  domain AUC  ROC-AUC of a LightGBM classifier trained to tell source rows
              from target rows (3-fold cross-validation)
  rate change absolute difference in the positive-class rate
Each is related to the drop in PR-AUC:
  E2: in-period PR-AUC of the target - transfer PR-AUC
  E3: harmonised in-domain PR-AUC of the target - cross-dataset PR-AUC
with Spearman correlations (i) over the 12 directions, using each
direction's median drop over the 20 model x imbalance combinations, with a
95% CI from resampling directions, and (ii) over all direction x model
points. Up to 50,000 rows per side are sampled for the shift measures.

Run from the project folder (about 20-40 minutes):
    python src\e4_shift.py
"""
import gc

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp, spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_score

N_MAX = 50_000
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- shift
def sample(X, n=N_MAX):
    return X if len(X) <= n else X.iloc[RNG.choice(len(X), n, replace=False)]


def psi(s, t, bins=10, eps=1e-4):
    s, t = s[~np.isnan(s)], t[~np.isnan(t)]
    if len(s) == 0 or len(t) == 0:
        return np.nan
    edges = np.unique(np.quantile(s, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                        # constant in the source
        return 0.0 if np.all(t == edges[0]) else np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    ps = np.histogram(s, edges)[0] / len(s) + eps
    pt = np.histogram(t, edges)[0] / len(t) + eps
    return float(np.sum((pt - ps) * np.log(pt / ps)))


def shift_measures(S, T, feats, y_s, y_t):
    S, T = sample(S[feats]).astype(float), sample(T[feats]).astype(float)
    ks, ps = [], []
    for c in feats:
        a, b = S[c].to_numpy(), T[c].to_numpy()
        a2, b2 = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a2) and len(b2):
            ks.append(ks_2samp(a2, b2).statistic)
        ps.append(psi(a, b))
    n = min(len(S), len(T), 20_000)
    X = pd.concat([S.iloc[:n], T.iloc[:n]], ignore_index=True)
    d = np.r_[np.zeros(n), np.ones(n)]
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=0)
    auc = cross_val_score(clf, X, d, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                          scoring="roc_auc").mean()
    return {"mean_ks": np.nanmean(ks), "mean_psi": np.nanmean(ps), "domain_auc": auc,
            "rate_change": abs(float(np.mean(y_t)) - float(np.mean(y_s)))}


# ---------------------------------------------------------------- data
def e2_sets(name):
    """Yield (early, late, train-by-period, test-by-period, features, label)."""
    if name == "european":
        from e1_conditions import FEATURES, TARGET, time_split
        from e2_time import periods
        sp = {k: time_split(v) for k, v in periods().items()}
        return "day1", "day2", sp, FEATURES, TARGET
    if name == "sparkov":
        import e2_sparkov as m
        df, feats = m.load()
        sp = {str(y): m.time_split(df[df.time.dt.year == y]) for y in (2019, 2020)}
        return "2019", "2020", sp, feats, m.TARGET
    import e2_more as m
    sp, feats, target = m.load_splits(name)
    early, late = m.PERIODS[name]
    return early, late, sp, feats, target


def e3_sets(pair):
    if pair == "fraud":
        import e3_fraud as m
        sp = {"banksim": m.time_split(m.load_banksim()), "sparkov": m.time_split(m.load_sparkov())}
        feats = m.HARMONISED + ["amt_ratio_missing", "age_band_missing", "male_missing"]
        return "banksim", "sparkov", sp, feats, m.TARGET
    import e3_credit as m
    sp = {"lendingclub": m.prepare(m.load_lendingclub), "homecredit": m.prepare(m.load_homecredit)}
    for parts in sp.values():
        for p in parts:
            for c in m.HARMONISED:
                if f"{c}_missing" not in p:
                    p[f"{c}_missing"] = np.float32(0)
    feats = m.HARMONISED + [f"{c}_missing" for c in m.HARMONISED]
    return "lendingclub", "homecredit", sp, feats, m.TARGET


# ---------------------------------------------------------------- drops
def e2_drops(runs_file, src, tgt):
    r = pd.read_csv(runs_file, dtype={"source": str, "target": str})
    key = ["model", "strategy"]
    inp = r[(r.source == tgt) & (r.target == tgt)].groupby(key).pr_auc.mean()
    tr = r[(r.source == src) & (r.target == tgt)].groupby(key).pr_auc.mean()
    return (inp - tr).rename("drop").dropna()


def e3_drops(runs_file, src, tgt):
    r = pd.read_csv(runs_file)
    h = r[r.features == "harmonised"]
    key = ["model", "strategy"]
    inp = h[(h.source == tgt) & (h.target == tgt)].groupby(key).pr_auc.mean()
    cr = h[(h.source == src) & (h.target == tgt)].groupby(key).pr_auc.mean()
    return (inp - cr).rename("drop").dropna()


E2 = {"european": "results/e2_runs.csv", "sparkov": "results/e2_sparkov_runs.csv",
      "ieee": "results/e2_ieee_runs.csv", "lendingclub": "results/e2_lendingclub_runs.csv"}
E3 = {"fraud": "results/e3_fraud_runs.csv", "credit": "results/e3_credit_runs.csv"}
LABEL = {"european": "European", "sparkov": "Sparkov", "ieee": "IEEE-CIS",
         "lendingclub": "Lending Club", "banksim": "BankSim", "homecredit": "Home Credit"}


def main():
    rows, points = [], []
    jobs = [("E2", n) for n in E2] + [("E3", p) for p in E3]
    for exp, name in jobs:
        a, b, sp, feats, target = e2_sets(name) if exp == "E2" else e3_sets(name)
        for src, tgt in [(a, b), (b, a)]:
            S, T = sp[src][0], sp[tgt][2]
            m = shift_measures(S, T, feats, S[target], T[target])
            drops = (e2_drops(E2[name], src, tgt) if exp == "E2"
                     else e3_drops(E3[name], src, tgt))
            if exp == "E2":
                label = f"{LABEL[name]} {src} -> {tgt}"
            else:
                label = f"{LABEL[src]} -> {LABEL[tgt]}"
            rows.append({"experiment": exp, "direction": label, **m,
                         "median_drop": drops.median(), "n_models": len(drops)})
            for (mod, st), v in drops.items():
                points.append({"experiment": exp, "direction": label, "model": mod,
                               "strategy": st, "drop": v, **m})
            print(f"{exp} {label:<38} KS {m['mean_ks']:.3f}  PSI {m['mean_psi']:.3f}  "
                  f"domain AUC {m['domain_auc']:.3f}  rate change {m['rate_change']:.4f}  "
                  f"median drop {drops.median():.3f}", flush=True)
        del sp
        gc.collect()

    table = pd.DataFrame(rows)
    pts = pd.DataFrame(points)
    measures = ["mean_ks", "mean_psi", "domain_auc", "rate_change"]
    corr = []
    for mname in measures:
        rho, p = spearmanr(table[mname], table.median_drop)
        boot = []
        for _ in range(10_000):
            i = RNG.integers(0, len(table), len(table))
            t = table.iloc[i]
            if t[mname].nunique() > 1 and t.median_drop.nunique() > 1:
                boot.append(spearmanr(t[mname], t.median_drop)[0])
        rho_all, p_all = spearmanr(pts[mname], pts["drop"])
        corr.append({"Shift measure": mname,
                     "Spearman rho (12 directions)": round(rho, 3),
                     "95% CI": f"{np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}",
                     "p": f"{p:.2g}",
                     f"rho (all {len(pts)} points)": round(rho_all, 3),
                     "p (all points)": f"{p_all:.2g}"})
    corr = pd.DataFrame(corr)
    pd.set_option("display.width", 250)
    print("\nShift and drop by direction")
    print(table.round(4).to_string(index=False))
    print("\nSpearman correlation between each shift measure and the PR-AUC drop")
    print(corr.to_string(index=False))

    table.round(4).to_csv("results/e4_shift.csv", index=False)
    pts.round(4).to_csv("results/e4_points.csv", index=False)
    corr.to_csv("results/e4_correlations.csv", index=False)
    plot(pts)
    print("\nSaved results/e4_shift.csv, e4_points.csv, e4_correlations.csv and fig4_e4.png")


def plot(pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.isotonic import IsotonicRegression

    fig, ax = plt.subplots(figsize=(7, 4.5))
    style = {"E2": ("#1f77b4", "o", "Across time (E2)"),
             "E3": ("#d62728", "s", "Across datasets (E3)")}
    for exp, (col, mk, lab) in style.items():
        p = pts[pts.experiment == exp]
        ax.scatter(p.domain_auc, p["drop"], s=18, alpha=0.6, color=col, marker=mk, label=lab)
    order = np.argsort(pts.domain_auc.to_numpy())
    fit = IsotonicRegression().fit(pts.domain_auc.to_numpy()[order], pts["drop"].to_numpy()[order])
    xs = np.linspace(pts.domain_auc.min(), pts.domain_auc.max(), 200)
    ax.plot(xs, fit.predict(xs), color="black", lw=1.5, label="Monotone fit")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Domain classifier ROC-AUC (source vs target)")
    ax.set_ylabel("PR-AUC drop")
    ax.legend(frameon=False, loc="upper left", scatterpoints=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/fig4_e4.png", dpi=300)


if __name__ == "__main__":
    main()