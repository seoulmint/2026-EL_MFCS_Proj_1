"""Automatic model construction, version 2: starts from the 7 RAW columns only, and shows every step.

Nothing is hand-made: no derived features, no month.  Everything below is decided on
training.csv only (stratified 5-fold CV x 3); testing.csv is used once, at the very end.

  STEP 1  distribution of every raw column
          -> the 11 candidate types of analysis/choose_distributions.py (7 to 10 of them apply to a given
             column, e.g. log-normal needs positive values), compared by held-out log-loss;
             normal is the default, a candidate must be clearly better to replace it.
             Only what bayes.py can model is applied: normal, log-normal (= normal on log(x)), KDE;
             anything else falls back to normal and is reported.
  STEP 2  feature subset
          -> all 2^7 - 1 = 127 subsets, each scored by cross-validated F1 (at its own best threshold).
             Subsets within 1 standard error of the best count as tied; among them, subsets that contain
             a correlated pair (|r| > 0.9 inside a class) are dropped; the one with the fewest features wins.
  STEP 3  optimization of the hyperparameters eps (and KDE bandwidth) and the threshold tau, by CV F1
  STEP 4  train on all of training.csv, evaluate once on testing.csv

Run from proj2/:
    python experiments/auto_select_raw.py            # prints everything (10 seconds to 1 minute)
    python experiments/auto_select_raw.py --pause    # waits for Enter between the steps (live demo)

Outputs: experiments/results_raw7.txt, experiments/auto_config_raw7.json, experiments/figures/raw7/*.png
The first automatic version (experiments/auto_select.py) is left unchanged.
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import auto_select as A            # noqa: E402  (folds, F1 curves, subset search, ...)
import choose_distributions as CD  # noqa: E402  (the 11-candidate distribution selector)
bayes = A.bayes
log = A.log
# choose_distributions imports a plotting module that changes the font; reset it for the tuning figures
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

RAW7 = ["avg_temp", "max_temp", "min_temp", "avg_hum", "max_hum", "min_hum", "power"]
NAME_OF = {"A1 평균기온": "avg_temp", "A2 최고기온": "max_temp", "A3 최저기온": "min_temp",
           "B1 평균습도": "avg_hum", "B2 최고습도": "max_hum", "B3 최저습도": "min_hum", "C 전력": "power"}
EN = {"정규": "normal", "로그정규": "log-normal", "감마": "gamma", "베타": "beta", "라플라스": "laplace",
      "혼합정규2": "mixture-2", "YJ변환": "yeo-johnson", "KDE": "KDE", "구간10": "bins-10",
      "분위수10": "quantile-10", "기상청": "KMA-bins"}
FIG = os.path.join(HERE, "figures", "raw7")


def banner(title, pause):
    log("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)
    if pause:
        try:
            input("(press Enter) ")
        except EOFError:
            pass


def to_model(feature, pick):
    """Translate the selector's choice into something bayes.py can model: (feature name, family, note)."""
    if pick == "정규":
        return feature, "gauss", ""
    if pick == "로그정규" and feature == "power":
        return "log_power", "gauss", "log-normal = normal distribution on log(power)"
    if pick == "KDE":
        return feature, "kde", ""
    return feature, "gauss", "'%s' is not implemented in bayes.py -> normal is used" % EN.get(pick, pick)


def metrics(pred, y):
    p, r, f, tp, fp, fn = A.prf(pred, y)
    return p, r, f, tp, fp, fn, float((pred == y).mean())


def compare_distributions():
    """Same procedure as CD.run(), but every comparison is printed.  Returns {feature: pick}."""
    _, x, yv = CD.load(CD.DATA_FILE)
    feats = CD.build_features(x)
    log("rule: a candidate must beat 'normal' by >= %.2f log-loss AND by >= %.0f standard errors to pass;"
        % (CD.PASS_GAIN, CD.PASS_SE))
    log("      among the passing ones within %.3f of the best, the simplest wins; if none passes: normal."
        % CD.TIE)
    log("log-loss = average of -log P(true label | x) on held-out days (lower is better).")
    log("(this step can take up to a minute)\n")
    picks = {}
    for korean, feature in NAME_OF.items():
        v, positive, bounded, cuts = feats[korean]
        results, base = {}, None
        for dist in CD.candidates(positive, bounded, cuts):
            _, _, loss, _ = CD.evaluate(v, yv, dist, cuts, CD.DEFAULT_SEED)
            if base is None:
                base = loss
                results[dist] = (loss.mean(), 0.0, 0.0)
            else:
                dl = loss - base
                results[dist] = (loss.mean(), dl.mean(), CD.se(dl))
        pick, passed = CD.choose(results)
        picks[feature] = (pick, passed)
        log("[%s]  %d candidates compared; normal log-loss = %.4f" % (feature, len(results), results["정규"][0]))
        shown = sorted((d for d in results if d != "정규"), key=lambda d: results[d][1])[:4]
        for d in shown:
            _, dm, ds = results[d]
            verdict = "PASS" if d in passed else "below the bar"
            log("      %-12s log-loss %.4f   vs normal %+.4f (SE %.4f)   %s" % (EN[d], results[d][0], dm, ds, verdict))
        log("      -> picked: %s%s" % (EN[pick], "" if passed else "  (nothing passed, normal stays)"))
    return picks


def show_pairs(label, X, y):
    bad = A.in_class_correlated_pairs(X, y)
    pairs = sorted("%s ~ %s" % tuple(sorted(p)) for p in bad)
    log("[%s] pairs with |correlation| > %.1f inside a class (they count the same evidence twice, so they are not used together):"
        % (label, A.INDEP_CORR))
    log("      " + ("; ".join(pairs) if pairs else "none"))
    return bad


def main():
    ap = argparse.ArgumentParser(description="automatic model construction from the 7 raw columns")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between the steps (live demo)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(FIG, exist_ok=True)
    X, yl = bayes.load_raw_data(os.path.join(A.DATA, "training.csv"))
    Xte, yte_l = bayes.load_raw_data(os.path.join(A.DATA, "testing.csv"))
    y, yte = np.array(yl), np.array(yte_l)
    folds = A.make_folds(y)

    log("AUTOMATIC MODEL CONSTRUCTION from the 7 raw columns (nothing hand-made)")
    log("  data   : training.csv, %d days (%d outliers); stratified %d-fold CV x %d repeats = %d scorings"
        % (len(y), y.sum(), A.K, A.REPEATS, len(folds)))
    log("  the 4 steps:")
    log("    STEP 1  distribution of each raw column   (11 candidate types, 7-10 apply per column, held-out log-loss)")
    log("    STEP 2  best feature subset               (all 127 subsets, CV F1, 1-SE + independence + fewest features)")
    log("    STEP 3  optimize eps and threshold tau    (maximize CV F1)")
    log("    STEP 4  final model                       (train on all training data, test ONCE on testing.csv)")
    log("  testing.csv is not touched until STEP 4.")

    # ------------------------------------------------------------------ step 1
    banner("STEP 1  distribution of each raw column  (11 candidate types, 7-10 apply per column; held-out log-loss, normal is the default)", args.pause)
    picks = compare_distributions()
    sel_names, sel_dists = [], {}
    log("\nwhat bayes.py can model:")
    for feature in RAW7:
        pick, _ = picks[feature]
        name, family, note = to_model(feature, pick)
        sel_names.append(name)
        sel_dists[name] = family
        log("  %-9s picked %-11s -> model feature %-9s (%s)%s" % (
            feature, EN[pick], name, family, ("   NOTE: " + note) if note else ""))

    # ------------------------------------------------------------------ step 2
    banner("STEP 2  best feature subset of 127  (CV F1 of every subset, 1-SE tie, independence, fewest features)", args.pause)
    log("score of one subset: for every threshold tau the F1 is averaged over the %d scorings; the best tau counts." % len(folds))
    log("rule: 1) subsets within 1 standard error of the best are tied  2) drop tied subsets with a correlated pair")
    log("      3) take the one with the FEWEST features (same count: the higher F1)\n")
    # the distributions chosen in step 1 are used as they are
    A.CANDIDATES = list(sel_names)
    bad = show_pairs("127 subsets", X, y)
    chosen = A.select_features(X, y, folds, sel_dists, bad, "127 subsets")
    cfg = dict(features=chosen["features"], dists={n: sel_dists[n] for n in chosen["features"]},
               prior="empirical", **A.DEFAULTS)

    # ------------------------------------------------------------------ step 3
    banner("STEP 3  optimize eps and the threshold tau of the chosen model  (maximize CV F1)", args.pause)
    log("chosen so far:", " + ".join(cfg["features"]))
    log("eps = variance smoothing; the best tau is re-searched for every eps value.\n")
    grids = {"eps": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0]}
    if any(d == "kde" for d in cfg["dists"].values()):
        grids["bw_scale"] = [0.25, 0.5, 1.0, 2.0, 4.0]
    for hp, grid in grids.items():
        rows = []
        for v in grid:
            P, R, F = A.mean_curves(A.cv_scores(X, y, folds, dict(cfg, **{hp: v})))
            ib = A.smooth_argmax(F)
            rows.append((v, P[ib], R[ib], F[ib], A.TAU_GRID[ib]))
            log("  %-8s=%-7g best-tau %.3f  P %.3f  R %.3f  F1 %.3f" % (hp, v, A.TAU_GRID[ib], P[ib], R[ib], F[ib]))
        top = max(r[3] for r in rows)
        dflt = [r for r in rows if r[0] == A.DEFAULTS[hp]][0]
        cfg[hp] = A.DEFAULTS[hp] if dflt[3] >= top - 0.002 else max(rows, key=lambda r: r[3])[0]
        log("  -> %s = %g   (the default is kept unless another value is better by more than 0.002)" % (hp, cfg[hp]))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(grid, [r[3] for r in rows], "ko-", label="F1")
        ax.plot(grid, [r[1] for r in rows], "o-", label="precision")
        ax.plot(grid, [r[2] for r in rows], "o-", label="recall")
        ax.axvline(cfg[hp], color="gray", ls="--")
        ax.set_xscale("log"); ax.set_xlabel(hp + "  (threshold re-tuned for every value)"); ax.set_ylabel("CV score")
        ax.set_title("tuning %s, features: %s" % (hp, " + ".join(cfg["features"]))); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_%s.png" % hp), dpi=120); plt.close(fig)

    P, R, F = A.mean_curves(A.cv_scores(X, y, folds, cfg))
    ib = A.smooth_argmax(F)
    cfg["threshold"] = float(round(A.TAU_GRID[ib], 3))
    i5 = int(np.argmin(np.abs(A.LOGIT_GRID)))
    log("  threshold: best tau %.3f (CV P %.3f R %.3f F1 %.3f); at the default tau = 0.5 the F1 is only %.3f"
        % (cfg["threshold"], P[ib], R[ib], F[ib], F[i5]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(A.TAU_GRID, P, label="precision"); ax.plot(A.TAU_GRID, R, label="recall"); ax.plot(A.TAU_GRID, F, "k", lw=2, label="F1")
    ax.axvline(cfg["threshold"], color="gray", ls="--")
    ax.set_xscale("logit"); ax.set_xlabel("threshold tau"); ax.set_ylabel("CV score")
    ax.set_title("tuning the threshold, features: " + " + ".join(cfg["features"])); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_threshold.png"), dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ step 4
    banner("STEP 4  train on all of training.csv, evaluate ONCE on testing.csv", args.pause)
    log("config:", json.dumps(cfg))
    params = bayes.training(X, yl, cfg)
    for nm, XX, yy in (("train (resubstitution)", X, y), ("TEST (2022, first and only look)", Xte, yte)):
        pred = np.array([bayes.predict(x, params) for x in XX])
        p, r, f, tp, fp, fn, acc = metrics(pred, yy)
        log("%-34s acc %.3f  P %.3f  R %.3f  F1 %.3f   TP=%d FP=%d FN=%d TN=%d"
            % (nm, acc, p, r, f, tp, fp, fn, len(yy) - tp - fp - fn))

    # ------------------------------------------------------------------ summary
    banner("SUMMARY OF THE PROCESS", False)
    log("STEP 1 distributions : " + ", ".join("%s=%s" % (n, sel_dists[n]) for n in sel_names))
    log("STEP 2 feature subset: 127 compared -> %s" % " + ".join(chosen["features"]))
    log("STEP 3 optimized     : eps = %g, threshold = %.3f" % (cfg["eps"], cfg["threshold"]))
    log("STEP 4 test (2022)   : precision %.1f%%, recall %.1f%%, F1 %.2f" % (100 * p, 100 * r, f))

    with open(os.path.join(HERE, "auto_config_raw7.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(HERE, "results_raw7.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(A.OUT) + "\n")


if __name__ == "__main__":
    main()
