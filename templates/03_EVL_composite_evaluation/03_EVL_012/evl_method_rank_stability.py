"""多方法排名一致性图

比较多种评价方法给出的名次，并用 Kendall 协同系数检验一致性。

数据列（data/data.csv，示例为模拟数据）：item, TOPSIS, Entropy, AHP, Grey, PCA
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.decomposition import PCA

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "data.csv"
OUTPUT_FILE = HERE / "output" / "preview.png"

PALETTE = ["#23609E", "#E39A2D", "#138D7D", "#CF5440", "#7C62B8", "#5C9E31", "#C95F93", "#3AA0C9"]
INK, MUTED, HAIR = "#1E2A36", "#6B7785", "#E3E8ED"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
_wanted = ["Arial", "Liberation Sans", "Microsoft YaHei", "PingFang SC", "SimHei",
           "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams.update({
    "font.family": [name for name in _wanted if name in _fonts],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9AA5B1",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.unicode_minus": False, "grid.color": HAIR, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "pdf.fonttype": 42, "svg.fonttype": "none",
})


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    rng = np.random.default_rng(12)
    truth = np.arange(10)
    return pd.DataFrame({"item": [f"Plan {i + 1}" for i in range(10)]} | {m: stats.rankdata(truth + rng.normal(0, s, 10)).astype(int) for m, s in
                        (("TOPSIS", 1), ("Entropy", 1.4), ("AHP", 1.2), ("Grey", 1.9), ("PCA", 2.4))})


def draw(data):
    rank = data.set_index("item")
    rank = rank.loc[rank.mean(axis=1).sort_values().index]
    n, m = rank.shape
    w = 12 * ((rank.sum(axis=1) - m * (n + 1) / 2) ** 2).sum() / (m ** 2 * (n ** 3 - n))
    p = stats.chi2.sf(m * (n - 1) * w, n - 1)
    fig, ax = canvas(f"Five methods largely agree (Kendall's W = {w:.2f})", f"Rank by method, sorted by mean rank; chi-square test p = {p:.1e}", (6.8, 5.2))
    y = np.arange(n)
    ax.hlines(y, rank.min(axis=1), rank.max(axis=1), color=HAIR, lw=11, capstyle="round")
    for k, method in enumerate(rank):
        ax.scatter(rank[method], y + (k - (m - 1) / 2) * .1, s=44, color=PALETTE[k], edgecolor="white", lw=.7, label=method, zorder=3)
    ax.scatter(rank.mean(axis=1), y, marker="|", s=420, color=INK, lw=2, zorder=2)
    ax.set(yticks=y, yticklabels=rank.index, ylim=(n - .4, -.6), xticks=range(1, n + 1), xlabel="Rank (1 = best); black tick = mean")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(-.02, 1), handletextpad=.1, columnspacing=1)
    return fig


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        demo_data().to_csv(DATA_FILE, index=False)
    figure = draw(pd.read_csv(DATA_FILE))
    figure.savefig(OUTPUT_FILE, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
