r"""E5: how much of the cross-dataset gap do cheap fixes recover?

For each E3 direction the model is the one used in Table 7 (read from
results/table7_e3_*.csv). Its gap is
    in-domain F1  (trained and tuned on the target, harmonised features)
  - cross F1      (trained and tuned on the source, tested on the target)
and each fix is scored on the same target test rows:
  (a) threshold:  the source model, threshold re-tuned on 1% of labelled
                  target rows
  (b) retrain_k:  retrained on the source rows plus k% (1, 5, 10) of
                  labelled target rows; threshold on the source validation
                  rows plus the same k% of target validation rows
  (c) importance: source rows weighted by the odds of a domain classifier
                  (source vs unlabelled target rows), clipped to [0.1, 10];
                  class weights are used in place of resampling for this fix
  (d) quantile:   every non-binary feature mapped to its quantile within its
                  own dataset (source and target separately, unlabelled)
"Labelled target rows" are drawn at random, per seed, from the target's
training and validation rows; the target test rows are never used.
Share recovered = (F1 after fix - cross F1) / (in-domain F1 - cross F1).

Results are appended to results/e5_runs.csv after every fit, so if the
window closes you can run the same command again and it continues.

Run from the project folder:
    python src\e5_fixes.py --seeds 0
    python src\e5_fixes.py --seeds 1 2 3 4
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from e2_more import filled
from e2_summary import NAMES, STRATS
from e2_time import best_threshold, fit, make_model

OUT = "results/e5_runs.csv"
CODE = {**{v: k for k, v in NAMES.items()}, **{v: k for k, v in STRATS.items()}}
LABEL = {"banksim": "BankSim", "sparkov": "Sparkov",
         "lendingclub": "Lending Club", "homecredit": "Home Credit"}


def load_pair(pair):
    """Return (splits by dataset, harmonised features, label column)."""
    if pair == "fraud":
        import e3_fraud as m
        sp = {"banksim": m.time_split(m.load_banksim().astype("float32")),
              "sparkov": m.time_split(m.load_sparkov().astype("float32"))}
        feats = m.HARMONISED + ["amt_ratio_missing", "age_band_missing", "male_missing"]
        return sp, feats, m.TARGET
    import e3_credit as m
    sp = {"lendingclub": m.prepare(m.load_lendingclub), "homecredit": m.prepare(m.load_homecredit)}
    for parts in sp.values():
        for p in parts:
            for c in m.HARMONISED:
                if f"{c}_missing" not in p:
                    p[f"{c}_missing"] = np.float32(0)
    return sp, m.HARMONISED + [f"{c}_missing" for c in m.HARMONISED], m.TARGET


def chosen(pair):
    t = pd.read_csv(f"results/table7_e3_{pair}.csv")
    out = {}
    for _, r in t.iterrows():
        src, tgt = [k for lab in r["Source -> target"].split(" -> ")
                    for k, v in LABEL.items() if v == lab]
        model, strat = r.Model.split(", ")
        out[(src, tgt)] = (CODE[model], CODE[strat])
    return out


def evaluate(y_tune, s_tune, y_test, s_test):
    thr = best_threshold(y_tune, s_tune)
    return {"f1": f1_score(y_test, (s_test >= thr).astype(int), zero_division=0),
            "pr_auc": average_precision_score(y_test, s_test)}


def fit_weighted(model, strategy, seed, X, y, w):
    if strategy != "none":                    # class weights replace resampling here
        w = w * compute_sample_weight("balanced", y)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", make_model(model, seed))])
    return pipe.fit(X, y, clf__sample_weight=w)


def run_direction(sp, feats, target, src, tgt, model, strat, seed, done, pair):
    s_tr, s_va, _ = sp[src]
    t_tr, t_va, t_te = sp[tgt]
    y_te = t_te[target].to_numpy()
    rng = np.random.default_rng(seed)
    pick = lambda df, k: df.iloc[np.sort(rng.choice(len(df), max(1, int(len(df) * k / 100)),
                                                    replace=False))]
    labelled = {k: (pick(t_tr, k), pick(t_va, k)) for k in (1, 5, 10)}
    direction = f"{LABEL[src]} -> {LABEL[tgt]}"

    def save(fix, res, t0):
        row = {"pair": pair, "direction": direction, "model": model, "strategy": strat,
               "seed": seed, "fix": fix, **res, "seconds": round(time.time() - t0, 1)}
        pd.DataFrame([row]).to_csv(OUT, mode="a", index=False, header=not os.path.exists(OUT))
        print(f"seed {seed} {direction:<28} {fix:<11} F1 {res['f1']:.3f}  "
              f"PR-AUC {res['pr_auc']:.3f}  ({row['seconds']}s)", flush=True)

    todo = lambda fix: (direction, fix, seed) not in done

    # cross-dataset model, and fix (a) which reuses it
    if todo("cross") or todo("threshold"):
        t0 = time.time()
        Xs, Xv, Xt, Xl1, Xl1v = filled(s_tr, s_va, t_te, *labelled[1], features=feats)
        pipe = fit(model, strat, seed, Xs, s_tr[target])
        s_test = pipe.predict_proba(Xt)[:, 1]
        if todo("cross"):
            save("cross", evaluate(s_va[target], pipe.predict_proba(Xv)[:, 1], y_te, s_test), t0)
        if todo("threshold"):
            yl = np.r_[labelled[1][0][target], labelled[1][1][target]]
            sl = np.r_[pipe.predict_proba(Xl1)[:, 1], pipe.predict_proba(Xl1v)[:, 1]]
            save("threshold", evaluate(yl, sl, y_te, s_test), t0)

    # in-domain reference
    if todo("in_domain"):
        t0 = time.time()
        Xs, Xv, Xt = filled(t_tr, t_va, t_te, features=feats)
        pipe = fit(model, strat, seed, Xs, t_tr[target])
        save("in_domain", evaluate(t_va[target], pipe.predict_proba(Xv)[:, 1], y_te,
                                   pipe.predict_proba(Xt)[:, 1]), t0)

    # (b) retrain with k% labelled target rows
    for k in (1, 5, 10):
        if not todo(f"retrain_{k}"):
            continue
        t0 = time.time()
        tr = pd.concat([s_tr, labelled[k][0]])
        va = pd.concat([s_va, labelled[k][1]])
        Xs, Xv, Xt = filled(tr, va, t_te, features=feats)
        pipe = fit(model, strat, seed, Xs, tr[target])
        save(f"retrain_{k}", evaluate(va[target], pipe.predict_proba(Xv)[:, 1], y_te,
                                      pipe.predict_proba(Xt)[:, 1]), t0)

    # (c) importance weighting (unlabelled target rows only)
    if todo("importance"):
        t0 = time.time()
        Xs, Xv, Xt, Xu = filled(s_tr, s_va, t_te, t_tr, features=feats)
        n = min(len(Xs), len(Xu), 100_000)
        ia = rng.choice(len(Xs), n, replace=False)
        ib = rng.choice(len(Xu), n, replace=False)
        dom = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=seed)
        dom.fit(pd.concat([Xs.iloc[ia], Xu.iloc[ib]]), np.r_[np.zeros(n), np.ones(n)])
        p = np.clip(dom.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
        w = np.clip(p / (1 - p), 0.1, 10.0)
        w = w / w.mean()
        pipe = fit_weighted(model, strat, seed, Xs, s_tr[target].to_numpy(), w)
        save("importance", evaluate(s_va[target], pipe.predict_proba(Xv)[:, 1], y_te,
                                    pipe.predict_proba(Xt)[:, 1]), t0)

    # (d) per-domain quantile normalisation (unlabelled)
    if todo("quantile"):
        t0 = time.time()
        Xs, Xv, Xt, Xu = filled(s_tr, s_va, t_te, t_tr, features=feats)
        cont = [c for c in feats if Xs[c].nunique() > 2]
        qs = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit(Xs[cont])
        qt = QuantileTransformer(n_quantiles=1000, subsample=200_000, random_state=0).fit(Xu[cont])
        Xs, Xv, Xt = Xs.copy(), Xv.copy(), Xt.copy()
        Xs[cont], Xv[cont], Xt[cont] = qs.transform(Xs[cont]), qs.transform(Xv[cont]), qt.transform(Xt[cont])
        pipe = fit(model, strat, seed, Xs, s_tr[target])
        save("quantile", evaluate(s_va[target], pipe.predict_proba(Xv)[:, 1], y_te,
                                  pipe.predict_proba(Xt)[:, 1]), t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--pairs", nargs="+", default=["fraud", "credit"])
    args = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.direction, old.fix, old.seed))
    for pair in args.pairs:
        combos = chosen(pair)
        sp, feats, target = load_pair(pair)
        for (src, tgt), (model, strat) in combos.items():
            print(f"\n{LABEL[src]} -> {LABEL[tgt]}: {NAMES[model]}, {STRATS[strat]}")
            for seed in args.seeds:
                run_direction(sp, feats, target, src, tgt, model, strat, seed, done, pair)
        del sp
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()