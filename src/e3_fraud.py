r"""E3 (fraud pair): transfer between BankSim and Sparkov, both directions.

Each dataset is split by time: earliest 70% train, next 10% validation,
last 20% test. Every model is fitted once per training set and scored on:
  - its own test set           (in-domain, harmonised features)
  - the other dataset's test   (cross-dataset, harmonised features)
The decision threshold always comes from the SOURCE validation rows.
A third fit per dataset uses all its own features ("full") and is scored
in-domain only, to measure what harmonisation costs.

Harmonised features (Table 3), all computed from each customer's PAST days
only (BankSim records time in days, so both datasets use whole days):
  log amount; amount / customer's mean amount on earlier days;
  8 spending groups (S1 Table); age band; gender;
  customer's transactions on the previous 1 and 7 days;
  first purchase at this merchant (no purchase there on an earlier day).

Results are appended to results/e3_fraud_runs.csv after every fit, so if
the window closes you can run the same command again and it continues.

Run from the project folder:
    python src\e3_fraud.py --seeds 0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from e2_more import filled, score
from e2_time import MODELS, STRATEGIES, fit

OUT = "results/e3_fraud_runs.csv"
TARGET = "y"
GROUPS = {  # S1 Table
    "groceries": ["es_food", "es_hyper", "grocery_pos", "grocery_net"],
    "restaurants": ["es_barsandrestaurants", "food_dining"],
    "transport": ["es_transportation", "gas_transport"],
    "travel": ["es_travel", "es_hotelservices", "travel"],
    "health": ["es_health", "es_wellnessandbeauty", "health_fitness", "personal_care"],
    "shopping": ["es_fashion", "es_tech", "es_home", "es_sportsandtoys",
                 "shopping_pos", "shopping_net", "home", "kids_pets"],
    "entertainment": ["es_leisure", "es_contents", "entertainment"],
    "other": ["es_otherservices", "misc_pos", "misc_net"],
}
TO_GROUP = {c: g for g, cats in GROUPS.items() for c in cats}
AGE_EDGES = [-np.inf, 18, 25, 35, 45, 55, 65, np.inf]   # BankSim bands 0..6
HARMONISED = (["log_amt", "amt_ratio", "age_band", "male", "n_prev_1d",
               "n_prev_7d", "first_at_merchant"] + [f"grp_{g}" for g in GROUPS])


def history(cust, merchant, day, amount):
    """Past-days-only behaviour features, vectorised with sorted keys."""
    big = int(day.max()) + 10
    c = pd.factorize(cust)[0].astype(np.int64)
    key = c * big + day
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    a_sorted = amount[order]
    prefix = np.concatenate([[0.0], np.cumsum(a_sorted)])
    start = np.searchsorted(k_sorted, c * big, "left")         # customer's first row
    before = np.searchsorted(k_sorted, key, "left")             # rows on earlier days
    n_before = before - start
    past_mean = np.where(n_before > 0,
                         (prefix[before] - prefix[start]) / np.maximum(n_before, 1), np.nan)
    n1 = before - np.searchsorted(k_sorted, key - 1, "left")
    n7 = before - np.searchsorted(k_sorted, key - 7, "left")

    pair = pd.factorize(pd.Series(cust).astype(str) + "|" + pd.Series(merchant).astype(str))[0]
    key2 = pair.astype(np.int64) * big + day
    k2 = np.sort(key2, kind="stable")
    seen = np.searchsorted(k2, key2, "left") - np.searchsorted(k2, pair * big, "left")
    return amount / past_mean, n1, n7, (seen == 0).astype(float)


def finish(df, native_cols):
    ratio, n1, n7, first = history(df.cust.to_numpy(), df.merchant.to_numpy(),
                                   df.day.to_numpy(np.int64), df.amount.to_numpy(float))
    out = pd.DataFrame({
        "log_amt": np.log1p(df.amount), "amt_ratio": ratio, "age_band": df.age_band,
        "male": df.male, "n_prev_1d": n1, "n_prev_7d": n7, "first_at_merchant": first,
    })
    grp = df.category.map(TO_GROUP)
    for g in GROUPS:
        out[f"grp_{g}"] = (grp == g).astype(float)
    for c in ["amt_ratio", "age_band", "male"]:                  # same flags in both datasets
        out[f"{c}_missing"] = out[c].isna().astype(float)
    out = pd.concat([out, native_cols.reset_index(drop=True)], axis=1)
    out[TARGET] = df.fraud.to_numpy()
    return out


def load_banksim():
    df = pd.read_csv("data/banksim/bs140513_032310.csv")
    for c in ["customer", "age", "gender", "merchant", "category"]:
        df[c] = df[c].astype(str).str.strip("'")
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    base = pd.DataFrame({
        "cust": df.customer, "merchant": df.merchant, "day": df.step,
        "amount": df.amount, "category": df.category,
        "age_band": pd.to_numeric(df.age, errors="coerce"),          # 'U' -> missing
        "male": df.gender.map({"M": 1.0, "F": 0.0}),                  # 'E', 'U' -> missing
        "fraud": df.fraud,
    })
    native = pd.concat([pd.get_dummies(df.category, prefix="cat", dtype=float),
                        pd.get_dummies(df.merchant, prefix="merch", dtype=float)], axis=1)
    return finish(base, native)


def load_sparkov():
    cols = ["trans_date_trans_time", "cc_num", "merchant", "category", "amt", "gender",
            "lat", "long", "city_pop", "dob", "merch_lat", "merch_long", "is_fraud"]
    df = pd.concat([pd.read_csv(f, usecols=cols) for f in
                    ["data/sparkov/fraudTrain.csv", "data/sparkov/fraudTest.csv"]],
                   ignore_index=True)
    t = pd.to_datetime(df.trans_date_trans_time)
    df = df.assign(t=t).sort_values("t", kind="stable").reset_index(drop=True)
    t = df.t
    age = (t - pd.to_datetime(df.dob)).dt.days / 365.25
    base = pd.DataFrame({
        "cust": df.cc_num, "merchant": df.merchant,
        "day": (t.dt.normalize() - t.dt.normalize().min()).dt.days,
        "amount": df.amt, "category": df.category,
        "age_band": pd.cut(age, AGE_EDGES, labels=False, right=True).astype(float),
        "male": df.gender.map({"M": 1.0, "F": 0.0}), "fraud": df.is_fraud,
    })
    native = pd.concat([
        pd.get_dummies(df.category, prefix="cat", dtype=float),
        pd.DataFrame({
            "hour": t.dt.hour, "weekday": t.dt.day_of_week,
            "log_city_pop": np.log1p(df.city_pop),
            "distance_km": 111.0 * np.hypot(df.lat - df.merch_lat,
                                            (df.long - df.merch_long) * np.cos(np.radians(df.lat))),
        })], axis=1)
    return finish(base, native)


def time_split(df):
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.80)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()

    data = {"banksim": load_banksim(), "sparkov": load_sparkov()}
    splits = {k: time_split(v.astype("float32")) for k, v in data.items()}
    full = {k: [c for c in v.columns if c != TARGET] for k, v in data.items()}
    for k, (tr, va, te) in splits.items():
        print(f"{k}: train {len(tr):,} ({int(tr[TARGET].sum()):,} frauds), "
              f"val {len(va):,} ({int(va[TARGET].sum()):,}), "
              f"test {len(te):,} ({int(te[TARGET].sum()):,}); "
              f"{len(HARMONISED) + 3} harmonised / {len(full[k])} full features")

    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.source, old.features, old.model, old.strategy, old.seed))

    harm = HARMONISED + ["amt_ratio_missing", "age_band_missing", "male_missing"]
    for seed in args.seeds:
        for model in args.models:
            for strat in args.strategies:
                for src in ["banksim", "sparkov"]:
                    other = "sparkov" if src == "banksim" else "banksim"
                    for feat_set, feats in [("harmonised", harm), ("full", full[src])]:
                        if (src, feat_set, model, strat, seed) in done:
                            continue
                        t0 = time.time()
                        tr, va, te = splits[src]
                        targets = [(src, te)] + ([(other, splits[other][2])]
                                                 if feat_set == "harmonised" else [])
                        X = filled(tr, va, *[t for _, t in targets], features=feats)
                        pipe = fit(model, strat, seed, X[0], tr[TARGET].astype(int))
                        s_val = pipe.predict_proba(X[1])[:, 1]
                        rows = []
                        for (tgt, test), X_te in zip(targets, X[2:]):
                            rows.append({"source": src, "target": tgt, "features": feat_set,
                                         "model": model, "strategy": strat, "seed": seed,
                                         **score(va[TARGET].astype(int), s_val,
                                                 test[TARGET].astype(int).to_numpy(),
                                                 pipe.predict_proba(X_te)[:, 1])})
                        secs = round(time.time() - t0, 1)
                        for r in rows:
                            r["seconds"] = secs
                        pd.DataFrame(rows).to_csv(OUT, mode="a", index=False,
                                                  header=not os.path.exists(OUT))
                        print(f"seed {seed} {model:<5}{strat:<8}{feat_set:<11}{src:<8} -> "
                              + "  ".join(f"{r['target']} {r['pr_auc']:.3f}" for r in rows)
                              + f"  ({secs}s)", flush=True)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()