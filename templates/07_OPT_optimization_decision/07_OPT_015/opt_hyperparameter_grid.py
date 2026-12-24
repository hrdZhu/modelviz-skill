"""超参数网格搜索热图

用交叉验证得分热图展示两个超参数的最优区域。

数据列（data/data.csv，示例为模拟数据）：C, gamma, fold, accuracy
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(15)
    rows = []
    for c in np.logspace(-2, 3, 11):
        for g in np.logspace(-4, 1, 11):
            u, v = np.log10(c), np.log10(g)
            score = .93 - .022 * (u + v + .4) ** 2 - .018 * (v + 1.6) ** 2
            for fold in range(5):
                rows.append([c, g, fold, np.clip(score + rng.normal(0, .012), .5, 1)])
    return pd.DataFrame(rows, columns=["C", "gamma", "fold", "accuracy"]).round(5)


def draw(data):
    table = data.groupby(["gamma", "C"])["accuracy"].agg(["mean", "sem"])
    mean, best = table["mean"].unstack(), table["mean"].idxmax()
    limit = table.loc[best, "mean"] - table.loc[best, "sem"]
    fig, ax = canvas(f"Best accuracy {table.loc[best, 'mean']:.3f} at C = {best[1]:.3g}, γ = {best[0]:.3g}", "Five-fold mean accuracy; the outline marks settings within one standard error of the best", (6.8, 5.5))
    z, n = mean.to_numpy(), mean.shape
    mesh = ax.imshow(z, cmap=SEQ, origin="lower", vmin=np.quantile(z, .1), aspect="auto")
    good = z >= limit
    for i, j in np.argwhere(good):
        for di, dj, line in ((0, 1, ([j + .5] * 2, [i - .5, i + .5])), (0, -1, ([j - .5] * 2, [i - .5, i + .5])), (1, 0, ([j - .5, j + .5], [i + .5] * 2)), (-1, 0, ([j - .5, j + .5], [i - .5] * 2))):
            a, b = i + di, j + dj
            if not (0 <= a < n[0] and 0 <= b < n[1]) or not good[a, b]:
                ax.plot(*line, color=PALETTE[1], lw=2.6, solid_capstyle="round")
    row, col = mean.index.get_loc(best[0]), mean.columns.get_loc(best[1])
    ax.scatter(col, row, marker="*", s=220, color=PALETTE[1], edgecolor="white")
    ax.set_xticks(range(0, n[1], 2), [f"{v:.2g}" for v in mean.columns[::2]])
    ax.set_yticks(range(0, n[0], 2), [f"{v:.1g}" for v in mean.index[::2]])
    ax.set(xlabel="Penalty C (log scale)", ylabel="Kernel width γ (log scale)")
    bare(ax)
    scale_bar(fig, mesh, ax, "Accuracy")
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
