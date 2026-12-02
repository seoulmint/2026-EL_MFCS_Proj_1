"""Figures for the Parameter Tuning slides (feature set 3, cross-validation on training.csv only).

Run from proj2/:   python slides/make_figures.py
Writes slides/figures/*.png.  Same folds, F1 and chosen configuration as experiments/compare_sets.py.
Needs numpy and matplotlib; the labels use the Malgun Gothic font (Windows).
"""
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
import compare_sets as CS  # noqa: E402  (folds, cross-validation helpers, chosen set)

OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

NAVY, BLUE, ORANGE, GRAY, LIGHT = "#1B2A41", "#2E6F95", "#E4572E", "#5C6B7A", "#D9DEE4"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 13,
    "axes.edgecolor": GRAY, "axes.labelcolor": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.spines.top": False, "axes.spines.right": False,
})

TAUS = np.round(np.arange(0.02, 0.951, 0.01), 2)      # plain (linear) threshold axis
TAU = 0.269                                            # the threshold chosen in compare_sets.py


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


def main():
    X, yl = CS.bayes.load_raw_data(os.path.join(CS.DATA, "training.csv"))
    y = np.array(yl)
    folds = CS.make_folds(y)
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
        ax.text(TAUS[ib] + (0.06 if pr == "empirical" else 0), 0.96, "최적 τ=%.2f\nF1 %.3f" % (TAUS[ib], Fp[ib]), color=col, fontsize=12,
                fontweight="bold", ha="center", va="center")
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
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
