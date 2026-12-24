"""投资组合有效前沿图

展示随机组合、有效前沿、最小方差与最大夏普组合。

数据列（data/data.csv，示例为模拟数据）：Bonds, Gold, Utilities, Tech, Energy
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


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
    rng = np.random.default_rng(17)
    market = rng.normal(.0004, .009, 750)
    frame = {n: m + b * market + rng.normal(0, s, 750) for n, m, b, s in (("Bonds", .00008, .05, .0022), ("Gold", .00022, -.05, .009), ("Utilities", .0002, .5, .006), ("Tech", .0007, 1.3, .011), ("Energy", .0004, .9, .013))}
    return pd.DataFrame(frame).round(6)


def draw(data):
    mean, cov, n = data.mean().to_numpy() * 252, data.cov().to_numpy() * 252, data.shape[1]
    risk = lambda w: np.sqrt(w @ cov @ w)
    rng = np.random.default_rng(0)
    W = rng.dirichlet(np.full(n, .6), 3000)
    cloud_risk, cloud_mean = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W)), W @ mean

    def solve(target=None):
        rule = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        if target is not None:
            rule.append({"type": "eq", "fun": lambda w: w @ mean - target})
        return minimize(lambda w: w @ cov @ w * 100, np.full(n, 1 / n), bounds=[(0, 1)] * n, constraints=rule).x

    low = solve()
    line = np.array([solve(t) for t in np.linspace(low @ mean, mean.max() * .999, 30)])
    fr, fm = np.array([risk(w) for w in line]), line @ mean
    top = line[(fm / fr).argmax()]
    fig, (ax, bar) = canvas(f"The best mix earns {top @ mean:.1%} at {risk(top):.1%} risk", "3,000 random long-only portfolios, efficient frontier, and weights of two key portfolios", (9, 4.8), ncols=2, width_ratios=[2.1, 1])
    dots = ax.scatter(cloud_risk * 100, cloud_mean * 100, c=cloud_mean / cloud_risk, cmap=SEQ, s=6, alpha=.6, lw=0)
    ax.plot(fr * 100, fm * 100, color=PALETTE[3], lw=2.6)
    for i, name in enumerate(data):
        ax.scatter(np.sqrt(cov[i, i]) * 100, mean[i] * 100, marker="D", s=36, color=INK, edgecolor="white", zorder=3)
        ax.annotate(name, (np.sqrt(cov[i, i]) * 100, mean[i] * 100), (6, -11), textcoords="offset points", size=8.5)
    for w, name, color in ((low, "Minimum risk", PALETTE[2]), (top, "Maximum Sharpe", PALETTE[1])):
        ax.scatter(risk(w) * 100, w @ mean * 100, marker="*", s=280, color=color, edgecolor=INK, lw=.7, zorder=4, label=name)
    ax.set(xlabel="Annual volatility, %", ylabel="Expected annual return, %")
    ax.legend(loc="upper left")
    scale_bar(fig, dots, ax, "Return / risk", location="bottom", shrink=.5)
    y = np.arange(n)
    bar.barh(y - .19, low, height=.34, color=PALETTE[2])
    bar.barh(y + .19, top, height=.34, color=PALETTE[1])
    for i in range(n):
        bar.text(low[i] + .01, i - .19, f"{low[i]:.0%}", va="center", size=8)
        bar.text(top[i] + .01, i + .19, f"{top[i]:.0%}", va="center", size=8)
    bar.set(yticks=y, yticklabels=data.columns, xticks=[], ylim=(n - .5, -.5), xlim=(0, max(low.max(), top.max()) * 1.2))
    panel(bar, "Weights")
    bare(bar)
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
