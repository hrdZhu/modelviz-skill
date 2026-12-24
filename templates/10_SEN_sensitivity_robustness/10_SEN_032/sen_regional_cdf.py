"""区域敏感性分布对比图 RSA

对比行为样本与非行为样本的参数累积分布识别敏感参数。

数据列（data/data.csv，示例为模拟数据）：Infiltration, Storage, Percolation, Recession, Routing, Snowmelt, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(22)
    X = rng.uniform(0, 1, (4000, 6))
    score = 1 - 2.6 * (X[:, 0] - .65) ** 2 - 1.1 * np.abs(X[:, 1] - .2) - .5 * (X[:, 2] * X[:, 3] - .3) ** 2 - .03 * X[:, 4] + rng.normal(0, .02, 4000)
    names = ["Infiltration", "Storage", "Percolation", "Recession", "Routing", "Snowmelt"]
    return pd.DataFrame(X, columns=names).assign(score=score).round(4)


def draw(data):
    keep, names = .1, [c for c in data if c != "score"]
    good = data["score"] >= data["score"].quantile(1 - keep)
    test = {c: stats.ks_2samp(data.loc[good, c], data.loc[~good, c]) for c in names}
    names.sort(key=lambda c: -test[c].statistic)
    clear = sum(t.statistic > .2 for t in test.values())
    fig, axes = canvas(f"Only {clear} parameters can be identified from the calibration data", f"Cumulative distribution of the best {keep:.0%} of runs against the rest; D = Kolmogorov-Smirnov distance", (8.6, 5.4), nrows=2, ncols=3, sharey=True)
    q = np.linspace(0, 1, 200)
    for ax, c in zip(axes.flat, names):
        a, b, d = np.sort(data.loc[good, c]), np.sort(data.loc[~good, c]), test[c].statistic
        grid = np.linspace(data[c].min(), data[c].max(), 200)
        fa, fb = np.searchsorted(a, grid) / len(a), np.searchsorted(b, grid) / len(b)
        color = PALETTE[0] if d > .2 else "#98A5B1"
        ax.fill_between(grid, fa, fb, color=color, alpha=.2, lw=0)
        ax.plot(grid, fa, color=color, lw=2.4)
        ax.plot(grid, fb, color=INK, lw=1.3, ls="--")
        i = np.abs(fa - fb).argmax()
        ax.plot([grid[i]] * 2, [fa[i], fb[i]], color=PALETTE[3], lw=2)
        ax.set(xlim=(grid[0], grid[-1]), ylim=(0, 1.01))
        panel(ax, c)
        ax.set_title(f"D = {d:.2f}", loc="right", size=9, color=PALETTE[3] if d > .2 else MUTED)
    fig.supxlabel("Parameter value (scaled)", size=9)
    fig.supylabel("Cumulative share of runs", size=9)
    fig.legend(handles=[Line2D([], [], color=PALETTE[0], lw=2.4, label="best runs"), Line2D([], [], color=INK, lw=1.3, ls="--", label="other runs")], loc="lower right", ncols=2)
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
