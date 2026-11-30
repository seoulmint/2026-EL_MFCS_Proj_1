"""training 데이터의 불쾌지수 분포를 label(0 = 정상, 1 = 이상치)로 나눠 그린다. testing.csv는 쓰지 않는다.

불쾌지수(기상청 식) = 0.81T + 0.01H(0.99T - 14.3) + 46.3
  - 오후 불쾌지수: T = 최고기온, H = 최저습도 (세트 6에서 쓰는 것)
  - 평균 불쾌지수: T = 평균기온, H = 평균습도 (비교용)

실행: python proj2/analysis/plot_discomfort.py
결과: proj2/figures/dist_discomfort.png (왼쪽 = 1년 전체, 오른쪽 = 6~9월만)
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_distributions import (AXIS, C0, C1, DATA_FILE, INK, INK2, OUT_DIR, SUMMER, bin_edges, draw_panel,
                                legend_handles, load, pvalue_text)

# 기상청 불쾌지수 단계 경계: 68 미만 낮음, 68~75 보통, 75~80 높음, 80 이상 매우 높음
STAGES = [(68, "보통"), (75, "높음"), (80, "매우 높음")]


def discomfort(t, h):
    return 0.81 * t + 0.01 * h * (0.99 * t - 14.3) + 46.3


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    months, x, y = load(DATA_FILE)
    rows = [
        ("오후 불쾌지수\n(최고기온·최저습도)", discomfort(x[:, 1], x[:, 5])),
        ("평균 불쾌지수\n(평균기온·평균습도)", discomfort(x[:, 0], x[:, 3])),
    ]
    views = [("1년 전체", np.ones(len(y), bool), 30), ("6~9월만", np.isin(months, SUMMER), 20)]

    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 6.4))
    for r, (name, v) in enumerate(rows):
        for c, (view_name, mask, n_bins) in enumerate(views):
            ax = axes[r, c]
            v0, v1 = v[mask & (y == 0)], v[mask & (y == 1)]
            edges = bin_edges(v[mask], False, n_bins)
            # 기상청 단계 경계 (실선 hairline, 그래프 범위 안에 있는 것만)
            for b, label in STAGES:
                if edges[0] < b < edges[-1]:
                    ax.axvline(b, color=AXIS, linewidth=0.9, zorder=0)
            draw_panel(ax, [(v0, C0), (v1, C1)], edges)
            ax.text(0.01, 0.97, pvalue_text([("정상", v0), ("이상치", v1)]), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
            ax.text(0.99, 0.97, f"n = {len(v0)} / {len(v1)}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=INK2)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_yticklabels([])
            ax.margins(y=0.25)
            if r == 0:
                ax.set_title(view_name, fontsize=10.5, color=INK, pad=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=9.5, color=INK, labelpad=8)

    fig.suptitle("불쾌지수 분포 (training, 2021)", x=0.07, ha="left", fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.07, 0.945,
             "불쾌지수 = 0.81T + 0.01H(0.99T - 14.3) + 46.3 (기상청 식). 세트 6은 위 줄(오후 불쾌지수)을 쓴다.\n"
             "회색 세로선 = 기상청 단계 경계 (68 이상 보통, 75 이상 높음, 80 이상 매우 높음). 정규성 p는 Shapiro 검정, 0.05보다 작으면 정규분포와 다르다.",
             ha="left", va="top", fontsize=9, color=INK2, linespacing=1.5)
    fig.legend(handles=legend_handles(), loc="upper right", bbox_to_anchor=(0.985, 0.999), ncol=3,
               frameon=False, fontsize=9, handlelength=1.6)
    fig.tight_layout(rect=(0.02, 0, 1, 0.905), h_pad=1.6, w_pad=1.2)
    fig.savefig(os.path.join(OUT_DIR, "dist_discomfort.png"), dpi=150)
    plt.close(fig)
    print("saved to", os.path.normpath(OUT_DIR))


if __name__ == "__main__":
    main()
