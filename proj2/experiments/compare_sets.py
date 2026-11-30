"""Compare the feature sets of FEATURE_SETS.md, tune the best one, evaluate on test once.

Run from proj2/:   python experiments/compare_sets.py
Needs numpy and matplotlib (bayes.py itself only needs the standard library).

Distributions follow FEATURE_SETS.md section 8: normal for everything, log-normal for the
power (= normal distribution on log_power), categorical + Laplace for the month.
Everything is decided on training.csv only (stratified 5-fold CV x 3).  testing.csv is used
once, at the very end, for the set that won the cross-validation.
Outputs: experiments/results_sets.txt, experiments/sets_best_config.json, experiments/figures/sets/*.png
"""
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
sys.path.insert(0, DATA)
import bayes  # noqa: E402

K, REPEATS, SEED = 5, 3, 2026                    # stratified K-fold, repeated
LOGIT_GRID = np.linspace(-7, 7, 57)              # thresholds, equally spaced in logit(P)
TAU_GRID = 1 / (1 + np.exp(-LOGIT_GRID))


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


FIG = os.path.join(HERE, "figures", "sets")
os.makedirs(FIG, exist_ok=True)

RAW7 = ["avg_temp", "max_temp", "min_temp", "avg_hum", "max_hum", "min_hum", "power"]
# name -> features   (A1/A2/A3 = avg/max/min temp, B1/B2/B3 = avg/max/min humidity, C = power)
SETS = [
    ("1   A2", ["max_temp"]),
    ("2   A2 + C", ["max_temp", "power"]),
    ("2'  A2 + logC", ["max_temp", "log_power"]),
    ("3   A2 + B3 + logC", ["max_temp", "min_hum", "log_power"]),
    ("4   A1 + A2 + A3 + logC", ["avg_temp", "max_temp", "min_temp", "log_power"]),
    ("5   A2 + A3 + logC", ["max_temp", "min_temp", "log_power"]),
    ("6   discomfort + logC", ["di_pm", "log_power"]),
    ("ctl C only", ["power"]),
    ("ctl A1 + A2 + A3", ["avg_temp", "max_temp", "min_temp"]),
    ("ctl all 7 raw columns", RAW7),
    ("ctl month only", ["month"]),
]
MAIN = [n for n, _ in SETS if not n.startswith("ctl")]
BASE = {"eps": 1e-3, "alpha": 1.0, "prior": "empirical"}

OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def fold_f1(fold_scores, tau):
    thr = math.log(tau / (1 - tau))
    return np.array([prf((s >= thr).astype(int), yv)[2] for s, yv in fold_scores])


def main():
    X, yl = bayes.load_raw_data(os.path.join(DATA, "training.csv"))
    Xte, yte_l = bayes.load_raw_data(os.path.join(DATA, "testing.csv"))
    y, yte = np.array(yl), np.array(yte_l)
    folds = make_folds(y)
    i5 = int(np.argmin(np.abs(LOGIT_GRID)))

    log("=" * 86)
    log("1. Feature sets of FEATURE_SETS.md, cross-validated on training.csv (each set with its own best threshold)")
    log("=" * 86)
    log("%-26s | %-22s | %-30s | %s" % ("set", "tau = 0.5   F1", "best tau   P / R / F1", "F1 standard error"))
    rows, curves = {}, {}
    for name, feats in SETS:
        cfg = dict(BASE, features=feats)
        fs = cv_scores(X, y, folds, cfg)
        P, R, F = mean_curves(fs)
        ib = smooth_argmax(F)
        se = fold_f1(fs, TAU_GRID[ib]).std(ddof=1) / math.sqrt(len(fs))
        rows[name] = dict(feats=feats, tau=float(TAU_GRID[ib]), p=P[ib], r=R[ib], f=F[ib], se=se, f05=F[i5])
        curves[name] = F
        log("%-26s | %.3f                  | %.3f      %.2f / %.2f / %.3f    | %.3f" % (
            name, F[i5], TAU_GRID[ib], P[ib], R[ib], F[ib], se))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name in MAIN:
        ax.plot(TAU_GRID, curves[name], label=name)
    ax.set_xscale("logit"); ax.set_xlabel("threshold tau"); ax.set_ylabel("CV F1")
    ax.set_title("Main feature sets: CV F1 vs. threshold (train only)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "main_sets_f1_vs_threshold.png"), dpi=120)
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [n for n, _ in SETS]
    vals = [rows[n]["f"] for n in names]
    ax.barh(range(len(names)), vals, xerr=[rows[n]["se"] for n in names],
            color=["tab:blue" if n in MAIN else "tab:gray" for n in names])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("CV F1 at the set's best threshold (bar = 1 standard error)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sets_cv_f1.png"), dpi=120)

    # ------------------------------------------------------------------
    log("\n" + "=" * 86)
    log("2. Which main set wins?  (highest CV F1; sets within 1 standard error of it are statistically tied)")
    log("=" * 86)
    best = max(MAIN, key=lambda n: rows[n]["f"])
    tied = [n for n in MAIN if rows[n]["f"] >= rows[best]["f"] - rows[best]["se"]]
    log("best:", best, " CV F1 %.3f (se %.3f)" % (rows[best]["f"], rows[best]["se"]))
    log("within 1 se:", "; ".join("%s (%.3f)" % (n, rows[n]["f"]) for n in tied))
    for a, b in (("4   A1 + A2 + A3 + logC", "5   A2 + A3 + logC"), ("3   A2 + B3 + logC", "5   A2 + A3 + logC"),
                 ("3   A2 + B3 + logC", "6   discomfort + logC"), ("2   A2 + C", "2'  A2 + logC")):
        log("  %-26s vs %-26s: %+.3f" % (a, b, rows[a]["f"] - rows[b]["f"]))

    # ------------------------------------------------------------------
    log("\n" + "=" * 86)
    log("3. Hyperparameter tuning of the winner, %s (CV on train only)" % best)
    log("=" * 86)
    cfg = dict(BASE, features=rows[best]["feats"])
    grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0]
    tab = []
    for e in grid:
        P, R, F = mean_curves(cv_scores(X, y, folds, dict(cfg, eps=e)))
        ib = smooth_argmax(F)
        tab.append((e, P[ib], R[ib], F[ib], TAU_GRID[ib]))
        log("  eps=%-8g best tau %.3f  P %.3f  R %.3f  F1 %.3f" % (e, TAU_GRID[ib], P[ib], R[ib], F[ib]))
    top = max(t[3] for t in tab)
    cfg["eps"] = BASE["eps"] if [t for t in tab if t[0] == BASE["eps"]][0][3] >= top - 0.002 else max(tab, key=lambda t: t[3])[0]
    log("  -> eps = %g  (the default is kept unless another value is better by more than 0.002)" % cfg["eps"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, [t[1] for t in tab], "o-", label="precision")
    ax.plot(grid, [t[2] for t in tab], "o-", label="recall")
    ax.plot(grid, [t[3] for t in tab], "ko-", label="F1")
    ax.axvline(cfg["eps"], color="gray", ls="--")
    ax.set_xscale("log"); ax.set_xlabel("variance smoothing eps  (threshold re-tuned for every value)"); ax.set_ylabel("CV score")
    ax.set_title("eps tuning: " + best); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_eps.png"), dpi=120)

    P, R, F = mean_curves(cv_scores(X, y, folds, cfg))
    ib = smooth_argmax(F)
    cfg["threshold"] = float(round(TAU_GRID[ib], 3))
    log("  threshold: best tau %.3f (CV P %.3f R %.3f F1 %.3f); at tau = 0.5: F1 %.3f" % (cfg["threshold"], P[ib], R[ib], F[ib], F[i5]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(TAU_GRID, P, label="precision"); ax.plot(TAU_GRID, R, label="recall"); ax.plot(TAU_GRID, F, "k", lw=2, label="F1")
    ax.axvline(cfg["threshold"], color="gray", ls="--")
    ax.set_xscale("logit"); ax.set_xlabel("threshold tau  (predict outlier if P(1|x) >= tau)"); ax.set_ylabel("CV score")
    ax.set_title("threshold tuning: " + best); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_threshold.png"), dpi=120)
    pri = {}
    for pr in ("empirical", "uniform"):
        P2, R2, F2 = mean_curves(cv_scores(X, y, folds, dict(cfg, prior=pr)))
        pri[pr] = (P2, R2, F2)
        log("  prior=%-9s at tau %.3f: F1 %.3f | with its own best tau: F1 %.3f (tau %.3f)" % (
            pr, cfg["threshold"], F2[ib], F2.max(), TAU_GRID[int(np.argmax(F2))]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    col = {"empirical": "tab:blue", "uniform": "tab:orange"}
    lab = {"empirical": "class-frequency prior (0.89 / 0.11)", "uniform": "uniform prior (0.5 / 0.5)"}
    for pr, (P2, R2, F2) in pri.items():
        axes[0].plot(TAU_GRID, F2, color=col[pr], lw=2, label=lab[pr])
        axes[0].axvline(TAU_GRID[int(np.argmax(F2))], color=col[pr], ls=":")
        axes[1].plot(TAU_GRID, P2, color=col[pr], ls="-", label="precision, " + pr)
        axes[1].plot(TAU_GRID, R2, color=col[pr], ls="--", label="recall, " + pr)
    axes[0].set_ylabel("CV F1"); axes[0].set_title("F1 vs. threshold (dotted = each curve's best tau)")
    axes[1].set_ylabel("CV score"); axes[1].set_title("precision (solid) and recall (dashed)")
    for ax in axes:
        ax.set_xscale("logit"); ax.set_xlabel("threshold tau")
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=7)
    fig.suptitle("Prior comparison, " + best + ": changing the prior only shifts the threshold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "tune_prior.png"), dpi=120)

    # ------------------------------------------------------------------
    log("\n" + "=" * 86)
    log("4. Final: train on all of training.csv, evaluate ONCE on testing.csv")
    log("=" * 86)
    log("config:", json.dumps(cfg))
    params = bayes.training(X, yl, cfg)
    for nm, XX, yy in (("train (resubstitution)", X, y), ("TEST", Xte, yte)):
        pred = np.array([bayes.predict(x, params) for x in XX])
        p, r, f, tp, fp, fn = prf(pred, yy)
        log("%-22s acc %.3f  P %.3f  R %.3f  F1 %.3f   TP=%d FP=%d FN=%d" % (nm, (pred == yy).mean(), p, r, f, tp, fp, fn))
    with open(os.path.join(HERE, "sets_best_config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(HERE, "results_sets.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
