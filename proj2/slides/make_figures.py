"""Figures for the slides: feature-set comparison, parameter tuning and the test outcome of the final model.

Run from proj2/:   python slides/make_figures.py
Writes slides/figures/*.png.  Same folds, F1 and chosen configuration as experiments/compare_sets.py.
Needs numpy and matplotlib; the labels use the Malgun Gothic font (Windows).
All choices come from cross-validation on training.csv; testing.csv is only used to draw the
outcome of the already chosen model (test_outcome.png), never to pick anything.
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import compare_sets as CS  # noqa: E402  (folds, cross-validation helpers, the feature sets)

OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# palette of project2_overview.pptx (theme: navy 16213E, blue 257DE0, orange F47230, gray 8A8F98)
NAVY, BLUE, ORANGE, GRAY, LIGHT, RED = "#16213E", "#257DE0", "#F47230", "#7B808A", "#E3E7ED", "#D62839"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 13,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.spines.top": False, "axes.spines.right": False,
})

TAUS = np.round(np.arange(0.02, 0.951, 0.01), 2)      # plain (linear) threshold axis
TAU = 0.269                                            # the threshold chosen in compare_sets.py

# the 10 sets of FEATURE_SETS.md (set 2' is reported in the text only), same order as CS.SETS without 2'
LABELS = ["1  최고기온", "2  최고기온+전력", "3  최고기온+최저습도+log전력", "4  기온 3개+log전력",
          "5  최고·최저기온+log전력", "6  불쾌지수+log전력",
          "대조  전력만", "대조  기온 3개", "대조  원 컬럼 7개", "대조  월만"]
PANELS = ["1 최고기온", "2 최고기온+전력", "3 최고기온+최저습도\n+log전력", "4 기온 3개\n+log전력",
          "5 최고·최저기온\n+log전력", "6 불쾌지수\n+log전력", "대조 전력만", "대조 기온 3개",
          "대조 원 컬럼 7개", "대조 월만"]


def curves_lin(fold_scores):
    """Mean precision / recall / F1 over the folds for every threshold of the linear grid."""
    P, R, F = (np.zeros(len(TAUS)) for _ in range(3))
    for s, yv in fold_scores:
        for i, t in enumerate(TAUS):
            p, r, f = CS.prf((s >= math.log(t / (1 - t))).astype(int), yv)[:3]
            P[i] += p; R[i] += r; F[i] += f
    n = len(fold_scores)
    return P / n, R / n, F / n


def at(tau, arr):
    return float(arr[int(np.argmin(np.abs(TAUS - tau)))])


def set_metrics(X, y, folds):
    """Cross-validated numbers of every set (same definitions as compare_sets.py)."""
    rows = []
    for name, feats in CS.SETS:
        fs = CS.cv_scores(X, y, folds, dict(CS.BASE, features=feats))
        P, R, F = CS.mean_curves(fs)
        ib = CS.smooth_argmax(F)
        tau = float(CS.TAU_GRID[ib])
        se = float(CS.fold_f1(fs, tau).std(ddof=1) / math.sqrt(len(fs)))
        rows.append(dict(name=name, f=float(F[ib]), se=se, tau=tau, lin=curves_lin(fs)))
    return rows


def fig_set_dots(rows):
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ypos = [0, 1, 2, 3, 4, 5, 6.6, 7.6, 8.6, 9.6]
    for y, r, lab in zip(ypos, rows, LABELS):
        col = ORANGE if lab.startswith("3 ") else (BLUE if not lab.startswith("대조") else GRAY)
        ax.errorbar(r["f"], y, xerr=r["se"], fmt="o", color=col, ms=11 if col == ORANGE else 8, capsize=4, lw=2)
        ax.text(r["f"] + r["se"] + 0.012, y, "%.3f" % r["f"], va="center", fontsize=12, color=col, fontweight="bold")
    ax.set_yticks(ypos); ax.set_yticklabels(LABELS, fontsize=12); ax.invert_yaxis()
    ax.set_xlim(0.4, 0.95)
    ax.axhline(5.8, color=LIGHT, lw=1.2)
    ax.set_xlabel("교차검증 F1  (세트별 최적 τ, 선 = 표준오차)")
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sets_cv.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_set_panels(rows):
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.8), sharey=True)
    for ax, r, lab in zip(axes.flat, rows, PANELS):
        P, R, F = r["lin"]
        ax.plot(TAUS, P, color=BLUE, lw=1.8)
        ax.plot(TAUS, R, color=ORANGE, lw=1.8)
        ax.plot(TAUS, F, color=NAVY, lw=2.8)
        ax.axvline(r["tau"], color=GRAY, ls="--", lw=1.2)
        hi = lab.startswith("3 ")
        ax.set_title("%s\n최적 τ=%.2f · F1 %.3f" % (lab, r["tau"], r["f"]), fontsize=11,
                     color=ORANGE if hi else NAVY, fontweight="bold" if hi else "normal")
        ax.set_xlim(0.02, 0.95); ax.set_ylim(0, 1.02)
        ax.set_xticks([0.2, 0.5, 0.8]); ax.tick_params(labelsize=10)
        ax.grid(axis="y", color=LIGHT, lw=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("교차검증 점수", fontsize=11)
    for ax in axes[1, :]:
        ax.set_xlabel("임계값 τ", fontsize=11)
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=2), plt.Line2D([], [], color=NAVY, lw=3)]
    fig.legend(h, ["precision", "recall", "F1"], loc="upper center", ncol=3, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(OUT, "sets_curves.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_test_outcome():
    """Where the finished model is right and wrong on the test year (description only)."""
    cfg = json.load(open(os.path.join(HERE, "..", "experiments", "sets_best_config.json")))
    X, yl = CS.bayes.load_raw_data(os.path.join(CS.DATA, "training.csv"))
    Xt, yt = CS.bayes.load_raw_data(os.path.join(CS.DATA, "testing.csv"))
    params = CS.bayes.training(X, yl, cfg)
    pred = [CS.bayes.predict(x, params) for x in Xt]
    xs = np.array([x[2] for x in Xt]); ps = np.array([x[7] for x in Xt])
    yt = np.array(yt); pred = np.array(pred)
    tn, tp = (yt == 0) & (pred == 0), (yt == 1) & (pred == 1)
    fn, fp = (yt == 1) & (pred == 0), (yt == 0) & (pred == 1)
    print("test outcome: TN %d TP %d FN %d FP %d" % (tn.sum(), tp.sum(), fn.sum(), fp.sum()))
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.axvspan(xs.min() - 2, 28, color=LIGHT, alpha=0.45, lw=0)
    ax.text(8.5, 345, "28℃ 미만 291일\n이상치 0일 · 경보 0일", ha="center", va="center", color=GRAY, fontsize=12.5, fontweight="bold")
    ax.scatter(xs[tn], ps[tn], s=14, color="#B8C2CC", label="정상, 맞힘 (%d)" % tn.sum(), zorder=2)
    ax.scatter(xs[tp], ps[tp], s=48, color=BLUE, label="이상치, 맞힘 (%d)" % tp.sum(), zorder=3)
    ax.scatter(xs[fn], ps[fn], s=95, marker="X", color=ORANGE, label="이상치, 놓침 (%d)" % fn.sum(), zorder=4)
    ax.scatter(xs[fp], ps[fp], s=85, marker="^", color=RED, label="정상, 오경보 (%d)" % fp.sum(), zorder=4)
    ax.axvline(28, color=GRAY, ls="--", lw=1.3)
    ax.set_xlim(xs.min() - 1, xs.max() + 1)
    ax.set_xlabel("최고기온 (℃)"); ax.set_ylabel("전력량")
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "test_outcome.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_tuning(X, y, folds):
    cfg = dict(CS.BASE, features=["max_temp", "min_hum", "log_power"])

    # ---------------------------------------------------------------- threshold
    fs = CS.cv_scores(X, y, folds, cfg)
    P, R, F = curves_lin(fs)
    print("threshold: F1 at 0.5 = %.3f, at 0.269 = %.3f (P %.3f, R %.3f); linear-grid max F1 %.3f at tau %.2f" % (
        at(0.5, F), at(TAU, F), at(TAU, P), at(TAU, R), F.max(), TAUS[int(np.argmax(F))]))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(TAUS, P, color=BLUE, lw=2.2, label="precision (정밀도)")
    ax.plot(TAUS, R, color=ORANGE, lw=2.2, label="recall (재현율)")
    ax.plot(TAUS, F, color=NAVY, lw=3.4, label="F1")
    for t, col, txt in ((0.5, GRAY, "기본값 τ=0.5\nF1 %.3f" % at(0.5, F)),
                        (TAU, NAVY, "선택 τ=0.27\nF1 %.3f" % at(TAU, F))):
        ax.plot([t, t], [0.2, at(t, F)], color=col, ls="--", lw=1.4)
        ax.plot([t], [at(t, F)], "o", color=col, ms=9, zorder=5)
        ax.text(t, 0.1, txt, color=col, fontsize=13, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.2))
    ax.set_xlim(0.02, 0.95); ax.set_ylim(0, 1.03)
    ax.set_xlabel("임계값 τ  (P(이상치|x) ≥ τ 이면 이상치로 판정)")
    ax.set_ylabel("교차검증 점수")
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "threshold.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---------------------------------------------------------------- eps
    grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0]
    f_eps = []
    for e in grid:
        _, _, Fe = CS.mean_curves(CS.cv_scores(X, y, folds, dict(cfg, eps=e)))
        f_eps.append(float(Fe[CS.smooth_argmax(Fe)]))
    print("eps F1:", ["%g:%.3f" % (e, f) for e, f in zip(grid, f_eps)])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(grid, f_eps, "-o", color=NAVY, lw=3, ms=8)
    for k, (e, f) in enumerate(zip(grid, f_eps)):
        ax.annotate("%.3f" % f, (e, f), xytext=(0, 11) if k < 5 else (26, 4), textcoords="offset points",
                    ha="center", fontsize=11, color=NAVY)
    ax.plot([1e-3], [f_eps[grid.index(1e-3)]], "o", color=ORANGE, ms=13, zorder=5)
    ax.axvspan(0.8e-6, 2e-3, color=LIGHT, alpha=0.55, lw=0)
    ax.text(1.5e-5, 0.52, "변화 없음", color=GRAY, fontsize=13)
    ax.text(2.5e-1, 0.52, "분산이 커져\n구별이 흐려짐", color=GRAY, fontsize=12, ha="center")
    ax.set_xscale("log"); ax.set_ylim(0.45, 0.93)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "1e-%d" % round(-math.log10(v)) if v < 0.5 else "%g" % v))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("분산 보정값 ε  (분산에 더하는 작은 값; ε마다 τ를 다시 맞춤)")
    ax.set_ylabel("교차검증 F1")
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "eps.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---------------------------------------------------------------- prior
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for pr, col, lab in (("empirical", BLUE, "데이터 비율 prior (0.89 / 0.11)"),
                         ("uniform", ORANGE, "균등 prior (0.5 / 0.5)")):
        _, _, Fp = curves_lin(CS.cv_scores(X, y, folds, dict(cfg, prior=pr)))
        ib = int(np.argmax(Fp))
        print("prior %s: best tau %.2f F1 %.3f ; F1 at 0.269 = %.3f" % (pr, TAUS[ib], Fp[ib], at(TAU, Fp)))
        ax.plot(TAUS, Fp, color=col, lw=3, label=lab)
        ax.plot([TAUS[ib]], [Fp[ib]], "o", color=col, ms=10)
        ax.text(TAUS[ib] + (0.06 if pr == "empirical" else 0), 0.96, "최적 τ=%.2f\nF1 %.3f" % (TAUS[ib], Fp[ib]),
                color=col, fontsize=12, fontweight="bold", ha="center", va="center")
        if pr == "uniform":
            ax.plot([TAU], [at(TAU, Fp)], "o", mfc="white", mec=col, mew=2, ms=9, zorder=5)
            ax.annotate("같은 τ=0.27에서는\n균등 prior F1 %.3f" % at(TAU, Fp), (TAU, at(TAU, Fp)),
                        xytext=(0.30, 0.36), color=col, fontsize=12, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=col, lw=1))
    ax.axvline(TAU, color=GRAY, ls=":", lw=1.4)
    ax.set_xlim(0.02, 0.95); ax.set_ylim(0, 1.08)
    ax.set_xlabel("임계값 τ"); ax.set_ylabel("교차검증 F1")
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "prior.png"), dpi=200, facecolor="white")
    plt.close(fig)


def main():
    X, yl = CS.bayes.load_raw_data(os.path.join(CS.DATA, "training.csv"))
    y = np.array(yl)
    folds = CS.make_folds(y)

    rows_all = set_metrics(X, y, folds)
    for r in rows_all:
        print("%-26s tau %.3f  F1 %.3f  se %.3f" % (r["name"], r["tau"], r["f"], r["se"]))
    rows = [r for r in rows_all if not r["name"].startswith("2'")]     # the 10 sets
    fig_set_dots(rows)
    fig_set_panels(rows)
    fig_tuning(X, y, folds)
    fig_test_outcome()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
