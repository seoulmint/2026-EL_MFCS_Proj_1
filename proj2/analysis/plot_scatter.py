"""training 데이터의 기온 × 습도 산포도를 그린다. testing.csv는 쓰지 않는다.

실행: python proj2/analysis/plot_scatter.py
결과: proj2/figures/ 아래 PNG 2개
  - scatter_pairs.png : 평균기온×평균습도, 최고기온×최고습도, 최저기온×최저습도
                        (위 = 1년 전체, 아래 = 6~9월만)
  - scatter_range.png : 평균·최고·최저를 한 그림에. 하루를 선분 하나로 그린다
                        새벽(최저기온, 최고습도) → 오후(최고기온, 최저습도), 점 = (평균기온, 평균습도)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from plot_distributions import C0, C1, DATA_FILE, INK, INK2, OUT_DIR, SUMMER, load

# 열 번호: 0 평균기온, 1 최고기온, 2 최저기온, 3 평균습도, 4 최고습도, 5 최저습도
PAIRS = [
    (0, 3, "평균기온 (°C)", "평균습도 (%)", "평균 × 평균"),
    (1, 4, "최고기온 (°C)", "최고습도 (%)", "최고 × 최고"),
    (2, 5, "최저기온 (°C)", "최저습도 (%)", "최저 × 최저"),
]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def scatter_two(ax, xv, yv, y, mask):
    # 정상을 먼저, 이상치를 위에. 흰 테두리로 겹친 점을 구분한다
    m0, m1 = mask & (y == 0), mask & (y == 1)
    ax.scatter(xv[m0], yv[m0], s=22, color=C0, alpha=0.6, edgecolors="white", linewidths=0.6)
    ax.scatter(xv[m1], yv[m1], s=26, color=C1, alpha=0.95, edgecolors="white", linewidths=0.6)


def legend_handles(kind="dot"):
    if kind == "dot":
        mk = dict(marker="o", linestyle="", markersize=7, markeredgecolor="white")
        return [Line2D([0], [0], color=C0, label="정상 (label 0)", **mk),
                Line2D([0], [0], color=C1, label="이상치 (label 1)", **mk)]
    return [Line2D([0], [0], color=C0, linewidth=2, marker="o", markersize=5, label="정상 (label 0)"),
            Line2D([0], [0], color=C1, linewidth=2, marker="o", markersize=5, label="이상치 (label 1)")]


def pairs_figure(months, x, y, fname):
    views = [("1년 전체", np.ones(len(y), bool)), ("6~9월만", np.isin(months, SUMMER))]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    for r, (view_name, mask) in enumerate(views):
        for c, (ti, hi, tname, hname, title) in enumerate(PAIRS):
            ax = axes[r, c]
            scatter_two(ax, x[:, ti], x[:, hi], y, mask)
            ax.set_xlabel(tname, fontsize=9)
            ax.set_ylabel(hname, fontsize=9)
            n0, n1 = int(np.sum(mask & (y == 0))), int(np.sum(mask & (y == 1)))
            ax.set_title(f"{title} · {view_name}  (n = {n0} / {n1})", fontsize=10.5, color=INK, pad=8)
            style(ax)
    fig.suptitle("기온 × 습도 산포도 (training, 2021)", x=0.05, ha="left", fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.05, 0.955, "같은 종류끼리 묶었다 (평균끼리, 최고끼리, 최저끼리). 위 = 1년 전체, 아래 = 이상치가 있는 6~9월만.",
             ha="left", va="top", fontsize=9, color=INK2)
    fig.legend(handles=legend_handles("dot"), loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=2,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.0, w_pad=1.5)
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close(fig)


def range_figure(months, x, y, fname):
    views = [("1년 전체", np.ones(len(y), bool)), ("6~9월만", np.isin(months, SUMMER))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (view_name, mask) in zip(axes, views):
        for lab, color, alpha, lw, s in ((0, C0, 0.22, 0.9, 16), (1, C1, 0.7, 1.1, 22)):
            m = mask & (y == lab)
            # 새벽(최저기온, 최고습도) → 오후(최고기온, 최저습도)
            segs = np.stack([np.column_stack([x[m, 2], x[m, 4]]), np.column_stack([x[m, 1], x[m, 5]])], axis=1)
            ax.add_collection(LineCollection(segs, colors=color, alpha=alpha, linewidths=lw))
            ax.scatter(x[m, 0], x[m, 3], s=s, color=color, alpha=min(1, alpha + 0.4),
                       edgecolors="white", linewidths=0.6, zorder=3)
        ax.autoscale()
        ax.set_xlabel("기온 (°C)", fontsize=9)
        ax.set_ylabel("습도 (%)", fontsize=9)
        n0, n1 = int(np.sum(mask & (y == 0))), int(np.sum(mask & (y == 1)))
        ax.set_title(f"{view_name}  (n = {n0} / {n1})", fontsize=10.5, color=INK, pad=8)
        style(ax)
    fig.suptitle("평균·최고·최저를 한 그림에 (training, 2021)", x=0.05, ha="left", fontsize=14, fontweight="bold",
                 y=0.985)
    fig.text(0.05, 0.925,
             "선분 하나 = 하루. 왼쪽 위 끝 = 새벽(최저기온, 최고습도), 오른쪽 아래 끝 = 오후(최고기온, 최저습도), "
             "점 = (평균기온, 평균습도).\n하루 중 기온이 가장 낮을 때 습도가 가장 높다고 가정한 그림이다 (보통 그렇다).",
             ha="left", va="top", fontsize=9, color=INK2, linespacing=1.5)
    fig.legend(handles=legend_handles("range"), loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=2,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.0)
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    months, x, y = load(DATA_FILE)
    pairs_figure(months, x, y, "scatter_pairs.png")
    range_figure(months, x, y, "scatter_range.png")
    print("saved to", os.path.normpath(OUT_DIR))


if __name__ == "__main__":
    main()
