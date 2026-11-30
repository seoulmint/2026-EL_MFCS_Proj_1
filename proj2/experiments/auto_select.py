"""Automatic model construction for the Naive Bayes outlier detector.

One command runs the WHOLE design process on training.csv only:

  1. distribution selection : for every candidate feature choose the family of
                              P(x|C) (gauss / kde / cat) by held-out log-likelihood
  2. feature selection      : exhaustive search over all feature subsets, scored by
                              cross-validated F1 (threshold tuned jointly),
                              1-standard-error rule + conditional-independence filter
  3. model selection        : compare "all Gaussian" with "per-feature distributions"
                              by cross-validated F1 and keep the better one
  4. hyperparameter tuning  : eps / KDE bandwidth / Laplace alpha, then the threshold
  5. final report           : train on the full training set, evaluate ONCE on testing.csv

Run from proj2/:   python experiments/auto_select.py
Needs numpy and matplotlib (bayes.py itself only needs the standard library).
Outputs: experiments/results.txt, experiments/auto_config.json, experiments/figures/*.png
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, DATA)
import bayes  # noqa: E402

K, REPEATS, SEED = 5, 3, 2026
LOGIT_GRID = np.linspace(-7, 7, 57)             # thresholds, equally spaced in logit(P)
TAU_GRID = 1 / (1 + np.exp(-LOGIT_GRID))
CANDIDATES = [n for n in bayes.FEATURES if n != "di_pm"]   # the 12 candidates of the automatic search
INDEP_CORR = 0.9                                # |corr| above this inside a class = "not independent"
DEFAULTS = {"eps": 1e-3, "bw_scale": 1.0, "alpha": 1.0}

OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


# ----------------------------------------------------------------------------
# metrics and cross-validation helpers
# ----------------------------------------------------------------------------
def prf_curve(scores, y):
    """Precision, recall, F1 of the rule  score >= threshold  for every threshold in the grid."""
    pred = scores[:, None] >= LOGIT_GRID[None, :]
    pos = (y == 1)[:, None]
    tp = (pred & pos).sum(0).astype(float)
    fp = pred.sum(0) - tp
    fn = pos.sum() - tp
    P = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    R = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros_like(tp), where=(P + R) > 0)
    return P, R, F


def prf(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def make_folds(y):
    """Stratified K-fold, repeated REPEATS times -> list of (train_idx, val_idx)."""
    rng = np.random.default_rng(SEED)
    folds = []
    for _ in range(REPEATS):
        assign = np.empty(len(y), dtype=int)
        for c in (0, 1):
            idx = rng.permutation(np.where(y == c)[0])
            assign[idx] = np.arange(len(idx)) % K
        for k in range(K):
            folds.append((np.where(assign != k)[0], np.where(assign == k)[0]))
    return folds


def cv_scores(X, y, folds, cfg):
    """Held-out log-odds for every fold: list of (scores, labels)."""
    labels = y.tolist()
    res = []
    for tr, va in folds:
        params = bayes.training([X[i] for i in tr], [labels[i] for i in tr], cfg)
        res.append((np.array([bayes.log_odds(X[i], params) for i in va]), y[va]))
    return res


def mean_curves(fold_scores):
    P = R = F = 0
    for s, yv in fold_scores:
        p, r, f = prf_curve(s, yv)
        P, R, F = P + p, R + r, F + f
    n = len(fold_scores)
    return P / n, R / n, F / n


def smooth_argmax(F):
    """argmax of a 3-point moving average: avoids picking a one-point spike."""
    Fs = np.convolve(np.pad(F, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return int(np.argmax(Fs))


# ----------------------------------------------------------------------------
# step 1: distribution family per feature
# ----------------------------------------------------------------------------
def choose_families(X, y, folds):
    log("Held-out mean log-likelihood of P(x|C) (true class, higher = better):")
    log("%-16s %-6s %9s %9s %9s  chosen" % ("feature", "", "gauss", "kde", "cat"))
    chosen = {}
    for name in CANDIDATES:
        fams = ["gauss", "kde"] if name not in bayes.CATEGORIES else ["gauss", "cat"]
        score = {}
        for fam in fams:
            tot, cnt = 0.0, 0
            for tr, va in folds:
                cfg = dict(features=[name], dists={name: fam})
                params = bayes.training([X[i] for i in tr], y[tr].tolist(), cfg)
                for i in va:
                    tot += bayes._loglik(params["models"][int(y[i])][0], bayes.FEATURES[name](X[i]))
                    cnt += 1
            score[fam] = tot / cnt
        # simplicity: prefer gauss unless another family is clearly better (> 0.02 nat)
        best = max(score, key=score.get)
        pick = "gauss" if (best != "gauss" and score[best] - score["gauss"] <= 0.02) else best
        chosen[name] = pick
        log("%-16s %-6s %9.3f %9s %9s  %s" % (
            name, "", score["gauss"], "%.3f" % score["kde"] if "kde" in score else "-",
            "%.3f" % score["cat"] if "cat" in score else "-", pick))
    return chosen


# ----------------------------------------------------------------------------
# step 2: exhaustive subset search with cached per-feature log-likelihood ratios
# ----------------------------------------------------------------------------
def build_llr_cache(X, y, folds, dists):
    """For every fold and feature: log P(x|1) - log P(x|0) on the held-out rows."""
    labels = y.tolist()
    cache = []
    for tr, va in folds:
        mats = []
        prior_lo = None
        for name in CANDIDATES:
            cfg = dict(features=[name], dists={name: dists[name]})
            params = bayes.training([X[i] for i in tr], [labels[i] for i in tr], cfg)
            prior_lo = math.log(params["prior"][1] / params["prior"][0])
            mats.append([bayes.log_odds(X[i], params) - prior_lo for i in va])
        cache.append((np.array(mats), prior_lo, y[va]))
    return cache


def search_subsets(cache):
    results = []
    n = len(CANDIDATES)
    for r in range(1, n + 1):
        for sub in itertools.combinations(range(n), r):
            idx = list(sub)
            P = R = F = 0
            for mats, prior_lo, yv in cache:
                p, rr, f = prf_curve(mats[idx].sum(0) + prior_lo, yv)
                P, R, F = P + p, R + rr, F + f
            m = len(cache)
            ib = int(np.argmax(F))
            results.append((F[ib] / m, P[ib] / m, R[ib] / m, float(TAU_GRID[ib]), tuple(CANDIDATES[i] for i in sub)))
    results.sort(key=lambda t: (-round(t[0], 3), len(t[4])))
    return results


def fold_f1_at(cache, sub, tau):
    idx = [CANDIDATES.index(s) for s in sub]
    thr = math.log(tau / (1 - tau))
    out = []
    for mats, prior_lo, yv in cache:
        out.append(prf((mats[idx].sum(0) + prior_lo >= thr).astype(int), yv)[2])
    return np.array(out)


def in_class_correlated_pairs(X, y):
    bad = set()
    for c in (0, 1):
        cols = {n: np.array([bayes.FEATURES[n](x) for x, l in zip(X, y) if l == c], dtype=float) for n in CANDIDATES}
        for a, b in itertools.combinations(CANDIDATES, 2):
            if abs(np.corrcoef(cols[a], cols[b])[0, 1]) > INDEP_CORR:
                bad.add(frozenset((a, b)))
    return bad


def select_features(X, y, folds, dists, bad_pairs, tag):
    cache = build_llr_cache(X, y, folds, dists)
    results = search_subsets(cache)
    top_f, _, _, top_tau, top_sub = results[0]
    fold_f1 = fold_f1_at(cache, top_sub, top_tau)
    se = float(fold_f1.std(ddof=1) / math.sqrt(len(fold_f1)))
    within = [t for t in results if t[0] >= top_f - se]
    def independent(t):
        return not any(frozenset(p) in bad_pairs for p in itertools.combinations(t[4], 2))

    eligible = [t for t in within if independent(t)]
    eligible.sort(key=lambda t: (len(t[4]), -t[0]))
    if not eligible:
        # fallback: no statistically tied subset is free of correlated pairs ->
        # take the independent subset with the best CV F1 (results are sorted by F1)
        eligible = [t for t in results if independent(t)][:1]
        log("[%s] no subset within 1 SE satisfies the independence filter -> fallback: best independent subset" % tag)
    log("[%s] %d subsets searched; best CV F1 %.3f (%s); standard error %.3f; %d within 1 SE, %d of them without correlated pairs"
        % (tag, len(results), top_f, " + ".join(top_sub), se, len(within), len(eligible)))
    log("[%s] top 8 by CV F1:" % tag)
    for f, p, r, t, sub in results[:8]:
        log("      F1 %.3f  P %.3f  R %.3f  tau %.3f  %s" % (f, p, r, t, " + ".join(sub)))
    log("[%s] simplest eligible:" % tag)
    for f, p, r, t, sub in eligible[:5]:
        log("      F1 %.3f  P %.3f  R %.3f  tau %.3f  %s" % (f, p, r, t, " + ".join(sub)))
    f, p, r, t, sub = eligible[0]
    return dict(features=list(sub), cv_f1=f, tau=t, se=se, results=results, cache=cache)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    global CANDIDATES, FIG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exclude", nargs="*", default=[], metavar="FEATURE",
                    help="candidate features to leave out (e.g. --exclude month)")
    ap.add_argument("--tag", default="", help="suffix for the output files (results_<tag>.txt, ...)")
    args = ap.parse_args()
    CANDIDATES = [n for n in CANDIDATES if n not in args.exclude]
    suffix = "_" + args.tag if args.tag else ""
    if args.tag:
        FIG = os.path.join(FIG, args.tag)
        os.makedirs(FIG, exist_ok=True)

    X, yl = bayes.load_raw_data(os.path.join(DATA, "training.csv"))
    Xte, yte_l = bayes.load_raw_data(os.path.join(DATA, "testing.csv"))
    y, yte = np.array(yl), np.array(yte_l)
    folds = make_folds(y)
    log("training.csv: %d days (%d outliers); stratified %d-fold CV x %d repeats; testing.csv is NOT used until step 5"
        % (len(y), y.sum(), K, REPEATS))

    log("\n" + "=" * 78 + "\nSTEP 1  distribution family of P(x|C) for every candidate feature\n" + "=" * 78)
    auto_dists = choose_families(X, y, folds)
    # baseline policy: Gaussian for every numeric feature (the discrete month is always categorical)
    gauss_dists = {n: ("cat" if n in bayes.CATEGORIES else "gauss") for n in CANDIDATES}

    log("\n" + "=" * 78 + "\nSTEP 2  feature selection (exhaustive search over %d subsets)\n" % (2 ** len(CANDIDATES) - 1) + "=" * 78)
    bad = in_class_correlated_pairs(X, y)
    log("feature pairs with |corr| > %.1f inside a class: %s" % (
        INDEP_CORR, "; ".join(sorted("%s~%s" % tuple(sorted(p)) for p in bad))))
    sel = {}
    sel["gauss"] = select_features(X, y, folds, gauss_dists, bad, "Gaussian")
    sel["auto"] = select_features(X, y, folds, auto_dists, bad, "per-feature dists")

    log("\n" + "=" * 78 + "\nSTEP 3  model selection: Gaussian vs. per-feature distributions\n" + "=" * 78)
    for k in ("gauss", "auto"):
        log("%-6s CV F1 %.3f  tau %.3f  features %s" % (k, sel[k]["cv_f1"], sel[k]["tau"], " + ".join(sel[k]["features"])))
    # keep the simpler all-Gaussian model unless per-feature distributions are better by more than 1 SE
    use = "auto" if sel["auto"]["cv_f1"] - sel["gauss"]["cv_f1"] > sel["gauss"]["se"] else "gauss"
    log("chosen model family:", use, "(per-feature distributions must beat the Gaussian model by more than one standard error)")
    chosen = sel[use]
    dists = {n: (auto_dists if use == "auto" else gauss_dists)[n] for n in chosen["features"]}
    cfg = dict(features=chosen["features"], dists=dists, prior="empirical", **DEFAULTS)

    log("\n" + "=" * 78 + "\nSTEP 4  hyperparameter tuning (CV on train only)\n" + "=" * 78)
    log("selected so far:", cfg)
    grids = {"eps": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0]}
    if any(d == "kde" for d in dists.values()):
        grids["bw_scale"] = [0.25, 0.5, 1.0, 2.0, 4.0]
    if any(d == "cat" for d in dists.values()):
        grids["alpha"] = [0.1, 0.5, 1.0, 2.0, 5.0]
    for hp, grid in grids.items():
        rows = []
        for v in grid:
            P, R, F = mean_curves(cv_scores(X, y, folds, dict(cfg, **{hp: v})))
            ib = smooth_argmax(F)
            rows.append((v, P[ib], R[ib], F[ib], TAU_GRID[ib]))
            log("  %-8s=%-7g best-tau %.3f  P %.3f  R %.3f  F1 %.3f" % (hp, v, TAU_GRID[ib], P[ib], R[ib], F[ib]))
        top = max(r[3] for r in rows)
        dflt = [r for r in rows if r[0] == DEFAULTS[hp]][0]
        cfg[hp] = DEFAULTS[hp] if dflt[3] >= top - 0.002 else max(rows, key=lambda r: r[3])[0]
        log("  -> %s = %g" % (hp, cfg[hp]))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(grid, [r[1] for r in rows], "o-", label="precision")
        ax.plot(grid, [r[2] for r in rows], "o-", label="recall")
        ax.plot(grid, [r[3] for r in rows], "ko-", label="F1")
        ax.axvline(cfg[hp], color="gray", ls="--")
        ax.set_xscale("log"); ax.set_xlabel(hp + "  (threshold re-tuned for every value)"); ax.set_ylabel("CV score")
        ax.set_title("tuning %s, features: %s" % (hp, " + ".join(cfg["features"]))); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_%s.png" % hp), dpi=120)

    P, R, F = mean_curves(cv_scores(X, y, folds, cfg))
    ib = smooth_argmax(F)
    cfg["threshold"] = float(round(TAU_GRID[ib], 3))
    i5 = int(np.argmin(np.abs(LOGIT_GRID)))
    log("  threshold: best tau %.3f (CV P %.3f R %.3f F1 %.3f); at tau = 0.5: F1 %.3f" % (cfg["threshold"], P[ib], R[ib], F[ib], F[i5]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(TAU_GRID, P, label="precision"); ax.plot(TAU_GRID, R, label="recall"); ax.plot(TAU_GRID, F, "k", lw=2, label="F1")
    ax.axvline(cfg["threshold"], color="gray", ls="--")
    ax.set_xscale("logit"); ax.set_xlabel("threshold tau  (predict outlier if P(1|x) >= tau)"); ax.set_ylabel("CV score")
    ax.set_title("tuning the threshold, features: " + " + ".join(cfg["features"])); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_threshold.png"), dpi=120)
    for pr in ("empirical", "uniform"):
        P2, R2, F2 = mean_curves(cv_scores(X, y, folds, dict(cfg, prior=pr)))
        log("  prior=%-9s at tau %.3f: F1 %.3f | with its own best tau: F1 %.3f" % (
            pr, cfg["threshold"], F2[ib], F2.max()))

    # reference: hand-made feature sets scored with the same cached machinery
    log("\nreference feature sets (distributions as chosen above, own best tau, CV on train):")
    ref = [("power only", ["power"]), ("max_temp only", ["max_temp"]), ("month only (date)", ["month"]),
           ("max_temp + power", ["max_temp", "power"]), ("max_temp + max_hum + power", ["max_temp", "max_hum", "power"]),
           ("3 temperatures", ["avg_temp", "max_temp", "min_temp"]),
           ("all 7 raw columns", ["avg_temp", "max_temp", "min_temp", "avg_hum", "max_hum", "min_hum", "power"])]
    fam = auto_dists if use == "auto" else gauss_dists
    names, vals = [], []
    ref.append(("earlier hand-picked: max_temp + min_hum + log_power", ["max_temp", "min_hum", "log_power"]))
    for nm, feats in ref + [("AUTO: " + " + ".join(cfg["features"]), cfg["features"])]:
        if any(f not in fam for f in feats):        # uses an excluded feature
            continue
        c2 = dict(cfg, features=feats, dists={f: fam[f] for f in feats})
        P3, R3, F3 = mean_curves(cv_scores(X, y, folds, c2))
        j = smooth_argmax(F3)
        log("  %-52s tau %.3f  P %.2f R %.2f F1 %.3f" % (nm, TAU_GRID[j], P3[j], R3[j], F3[j]))
        names.append(nm); vals.append(F3[j])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(range(len(names)), vals, color=["tab:gray"] * (len(names) - 1) + ["tab:red"])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("CV F1 (own best threshold)"); ax.set_title("Feature sets compared (train CV)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "featureset_comparison.png"), dpi=120)

    log("\n" + "=" * 78 + "\nSTEP 5  final model, trained on all of training.csv, evaluated once on testing.csv\n" + "=" * 78)
    log("config:", json.dumps(cfg))
    params = bayes.training(X, yl, cfg)
    for nm, XX, yy in (("train (resubstitution)", X, y), ("TEST", Xte, yte)):
        pred = np.array([bayes.predict(x, params) for x in XX])
        p, r, f, tp, fp, fn = prf(pred, yy)
        log("%-22s acc %.3f  P %.3f  R %.3f  F1 %.3f   TP=%d FP=%d FN=%d" % (nm, (pred == yy).mean(), p, r, f, tp, fp, fn))
    with open(os.path.join(HERE, "auto_config%s.json" % suffix), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(HERE, "results%s.txt" % suffix), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
