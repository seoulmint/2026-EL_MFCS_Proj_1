"""특징별 히스토그램에 정규분포와 로그정규분포 곡선을 겹쳐 그린다. training만 쓰고 testing.csv는 쓰지 않는다.

- Naive Bayes가 실제로 쓰는 것처럼 1년 전체 데이터로 label별 분포를 맞춘다 (표준편차는 n으로 나눔)
- 정규분포    : 평균 μ, 표준편차 σ
- 로그정규분포: log(x)의 평균·표준편차. 원래 단위의 밀도 = 정규(log x) / x
- 값에 0 이하가 있으면 log를 취할 수 없어 로그정규 곡선을 그리지 않는다 (정상일 기온)

실행: python proj2/analysis/plot_normal_vs_lognormal.py
결과: proj2/figures/fit_normal_lognormal.png (왼쪽 = 정상, 오른쪽 = 이상치)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_distributions import C0, C1, DATA_FILE, INK, INK2, OUT_DIR, bin_edges, load

C_NORMAL = INK          # 정규분포 곡선
C_LOGNORMAL = "#00b894"  # 로그정규분포 곡선 (범주형 3번, 청록)

# (이름, 정수 여부, 분포 결정 결과)
FEATURES = [
    ("평균기온 (°C)", False, "정규"),
    ("최고기온 (°C)", False, "정규"),
    ("최저기온 (°C)", False, "정규"),
    ("평균습도 (%)", False, "정규"),
    ("최고습도 (%)", True, "정규"),
    ("최저습도 (%)", True, "정규"),
    ("전력", False, "로그정규"),
    ("오후 불쾌지수", False, "정규"),
]


def normal_pdf(t, mu, sd):
    return np.exp(-(t - mu) ** 2 / (2 * sd ** 2)) / np.sqrt(2 * np.pi * sd ** 2)


def lognormal_pdf(t, mu, sd):
    return normal_pdf(np.log(t), mu, sd) / t


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    months, x, y = load(DATA_FILE)
    di_pm = 0.81 * x[:, 1] + 0.01 * x[:, 5] * (0.99 * x[:, 1] - 14.3) + 46.3
    columns = [x[:, j] for j in range(7)] + [di_pm]

    fig, axes = plt.subplots(len(FEATURES), 2, figsize=(11, 2.2 * len(FEATURES)))
    for r, ((name, is_int, chosen), v) in enumerate(zip(FEATURES, columns)):
        for c, (lab, color, n_bins) in enumerate([(0, C0, 28), (1, C1, 12)]):
            ax = axes[r, c]
            u = v[y == lab]
            edges = bin_edges(u, is_int, n_bins)
            ax.hist(u, bins=edges, density=True, histtype="stepfilled", color=color, alpha=0.28, linewidth=0)
            ax.hist(u, bins=edges, density=True, histtype="step", color=color, linewidth=1.0)

            pad = 0.08 * (edges[-1] - edges[0])
            ts = np.linspace(edges[0] - pad, edges[-1] + pad, 400)
            ax.plot(ts, normal_pdf(ts, u.mean(), u.std()), color=C_NORMAL, linewidth=2)
            if u.min() > 0:
                lu = np.log(u)
                tp = ts[ts > 0]
                ax.plot(tp, lognormal_pdf(tp, lu.mean(), lu.std()), color=C_LOGNORMAL, linewidth=2)
                note = f"평균 {u.mean():.1f} · 표준편차 {u.std():.1f}"
            else:
                note = f"평균 {u.mean():.1f} · 표준편차 {u.std():.1f} · 0 이하 값이 있어 로그정규 없음"
            if c == 0:
                note = f"선택: {chosen}   |   " + note
            ax.text(0.01, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
            ax.text(0.99, 0.97, f"n = {len(u)}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=INK2)
            ax.set_xlim(ts[0], ts[-1])
            ax.margins(y=0.25)
            ax.set_yticklabels([])
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title("정상 (label 0)" if lab == 0 else "이상치 (label 1)", fontsize=10.5, color=INK, pad=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=9.5, color=INK, labelpad=8)

    fig.suptitle("정규분포 vs 로그정규분포 (training, 2021)", x=0.06, ha="left",
                 fontsize=14, fontweight="bold", y=0.997)
    fig.text(0.06, 0.982,
             "1년 전체 데이터로 label별 분포를 맞췄다 (Naive Bayes가 쓰는 그대로). 막대는 각 label 안의 비율(밀도)이다.\n"
             "왼쪽 칸의 '선택'은 교차검증으로 고른 분포 (FEATURE_SETS.md 8장). 기온의 정상일은 영하가 있어 로그정규를 쓸 수 없다.",
             ha="left", va="top", fontsize=9, color=INK2, linespacing=1.5)
    handles = [
        Patch(facecolor=C0, alpha=0.5, edgecolor=C0, label="정상 실제 분포"),
        Patch(facecolor=C1, alpha=0.5, edgecolor=C1, label="이상치 실제 분포"),
        Line2D([0], [0], color=C_NORMAL, linewidth=2, label="정규분포"),
        Line2D([0], [0], color=C_LOGNORMAL, linewidth=2, label="로그정규분포"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.958), ncol=4,
               frameon=False, fontsize=9, handlelength=1.6)
    fig.tight_layout(rect=(0.02, 0, 1, 0.945), h_pad=1.4, w_pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, "fit_normal_lognormal.png"), dpi=150)
    plt.close(fig)
    print("saved to", os.path.normpath(OUT_DIR))


if __name__ == "__main__":
    main()
