"""training 데이터의 특징별 분포를 label(0 = 정상, 1 = 이상치)로 나눠 그린다.

특징·분포·하이퍼파라미터를 고르는 분석이므로 testing.csv는 쓰지 않는다.
testing은 마지막 성능 평가에만 쓴다.

실행: python proj2/analysis/plot_distributions.py
결과: proj2/figures/ 아래 PNG 2개
  - dist_features.png : 특징별 히스토그램 + 같은 평균·표준편차의 정규분포 곡선
                        (왼쪽 = 1년 전체, 오른쪽 = 6~9월만)
  - dist_month.png    : 월별 정상/이상치 일수
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "..", "data", "training.csv")
OUT_DIR = os.path.join(HERE, "..", "figures")

SUMMER = [6, 7, 8, 9]

# (열 번호 또는 "logpower", 이름, 정수 여부)
FEATURES = [
    (0, "평균기온 (°C)", False),
    (1, "최고기온 (°C)", False),
    (2, "최저기온 (°C)", False),
    (3, "평균습도 (%)", False),
    (4, "최고습도 (%)", True),
    (5, "최저습도 (%)", True),
    (6, "전력", False),
    ("logpower", "log(전력)", False),
]

# 색: 범주형 1번(파랑), 2번(주황). 글자·축은 회색 계열
C0, C1 = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load(path):
    """bayes.py의 load_raw_data와 같은 형식으로 읽는다."""
    months, xs, ys = [], [], []
    with open(path) as f:
        f.readline()
        for line in f:
            t = line.strip().split(", ")
            months.append(int(t[0][5:7]))
            xs.append([float(v) for v in t[1:8]])
            ys.append(int(t[8]))
    return np.array(months), np.array(xs), np.array(ys)


def column(x, key):
    return np.log(x[:, 6]) if key == "logpower" else x[:, key]


def bin_edges(values, is_int, n_bins):
    lo, hi = values.min(), values.max()
    if is_int:
        width = max(1, int(np.ceil((hi - lo + 1) / n_bins)))
        return np.arange(np.floor(lo) - 0.5, hi + width + 0.5, width)
    return np.linspace(lo, hi, n_bins + 1)


def draw_panel(ax, groups, edges):
    """groups: [(값 배열, 색)]. 히스토그램(밀도)과 정규분포 곡선을 겹쳐 그린다."""
    xs = np.linspace(edges[0], edges[-1], 300)
    for v, c in groups:
        if len(v) == 0:
            continue
        ax.hist(v, bins=edges, density=True, histtype="stepfilled", color=c, alpha=0.28, linewidth=0)
        ax.hist(v, bins=edges, density=True, histtype="step", color=c, linewidth=1.0)
        mu, sd = v.mean(), v.std()
        if sd > 0:
            ax.plot(xs, stats.norm.pdf(xs, mu, sd), color=c, linewidth=2)


def pvalue_text(groups):
    parts = []
    for name, v in groups:
        p = stats.shapiro(v).pvalue if len(v) >= 8 else float("nan")
        parts.append(f"{name} p={p:.3f}")
    return "정규성  " + " · ".join(parts)


def legend_handles():
    return [
        Patch(facecolor=C0, alpha=0.5, edgecolor=C0, label="정상 (label 0)"),
        Patch(facecolor=C1, alpha=0.5, edgecolor=C1, label="이상치 (label 1)"),
        Line2D([0], [0], color=INK2, linewidth=2, label="선: 같은 평균·표준편차의 정규분포"),
    ]


def feature_figure(months, x, y, fname):
    # 열 0 = 1년 전체, 열 1 = 6~9월만
    views = [
        ("1년 전체", np.ones(len(y), bool), 30),
        ("6~9월만", np.isin(months, SUMMER), 20),
    ]
    fig, axes = plt.subplots(len(FEATURES), 2, figsize=(11, 2.15 * len(FEATURES)))
    for r, (key, name, is_int) in enumerate(FEATURES):
        v = column(x, key)
        for c, (view_name, mask, n_bins) in enumerate(views):
            ax = axes[r, c]
            v0, v1 = v[mask & (y == 0)], v[mask & (y == 1)]
            draw_panel(ax, [(v0, C0), (v1, C1)], bin_edges(v[mask], is_int, n_bins))
            ax.text(0.01, 0.97, pvalue_text([("정상", v0), ("이상치", v1)]), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
            ax.text(0.99, 0.97, f"n = {len(v0)} / {len(v1)}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=INK2)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(view_name, fontsize=10.5, color=INK, pad=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=9.5, color=INK, labelpad=8)
            ax.set_yticklabels([])
            ax.margins(y=0.25)

    fig.suptitle("특징별 분포 (training, 2021)", x=0.06, ha="left", fontsize=14, fontweight="bold", y=0.997)
    fig.text(0.06, 0.982,
             "각 그룹 안에서 비율(밀도)로 그려 개수 차이를 없앴다. 이상치가 모두 6~9월에 있어서 오른쪽은 같은 기간의 정상일과 비교한다.\n"
             "정규성 p는 Shapiro 검정, 0.05보다 작으면 정규분포와 다르다.",
             ha="left", va="top", fontsize=9, color=INK2, linespacing=1.5)
    fig.legend(handles=legend_handles(), loc="upper right", bbox_to_anchor=(0.985, 0.999), ncol=3,
               frameon=False, fontsize=9, handlelength=1.6)
    fig.tight_layout(rect=(0.02, 0, 1, 0.972), h_pad=1.4, w_pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close(fig)


def month_figure(months, y, fname):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    m = np.arange(1, 13)
    n0 = np.array([np.sum((months == k) & (y == 0)) for k in m])
    n1 = np.array([np.sum((months == k) & (y == 1)) for k in m])
    ax.bar(m, n0, width=0.7, color=C0, edgecolor="white", linewidth=1)
    ax.bar(m, n1, width=0.7, bottom=n0, color=C1, edgecolor="white", linewidth=1)
    for k, a, b in zip(m, n0, n1):
        if b > 0:
            ax.text(k, a + b + 0.6, f"{b}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(m)
    ax.set_xticklabels([f"{k}월" for k in m], fontsize=8)
    ax.set_ylabel("일수", color=INK)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(0, 36)
    fig.suptitle("월별 정상·이상치 일수 (training, 2021)", x=0.08, ha="left", fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.08, 0.89, "막대 위 숫자 = 그 달의 이상치 일수", ha="left", va="top", fontsize=9, color=INK2)
    fig.legend(handles=legend_handles()[:2], loc="upper right", bbox_to_anchor=(0.985, 0.9), ncol=2,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    months, x, y = load(DATA_FILE)
    feature_figure(months, x, y, "dist_features.png")
    month_figure(months, y, "dist_month.png")
    print("saved to", os.path.normpath(OUT_DIR))


if __name__ == "__main__":
    main()
