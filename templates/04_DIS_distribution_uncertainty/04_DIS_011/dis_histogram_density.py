"""直方图与密度拟合图

用直方图、核密度和均值中位数标注概括单变量分布。

数据列（data/data.csv，示例为模拟数据）：income
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def demo_data():
    rng = np.random.default_rng(11)
    return pd.DataFrame({"income": np.r_[rng.lognormal(3.6, .42, 520), rng.normal(95, 9, 60)].round(2)})


def draw(data):
    value = data.iloc[:, 0].dropna().to_numpy()
    mean, med = value.mean(), np.median(value)
    fig, ax = canvas("Income is right-skewed with a small affluent bump", f"n = {len(value)}; skewness {stats.skew(value):.2f}, kurtosis {stats.kurtosis(value):.2f}; bins by the Freedman-Diaconis rule", (6.8, 4.5))
    _, edges, bars = ax.hist(value, bins="fd", density=True, color="#BFD3E4", edgecolor="white", lw=1.4)
    low, high = np.quantile(value, [.25, .75])
    for left, bar in zip(edges, bars):
        if low <= left + bar.get_width() / 2 <= high:
            bar.set_facecolor("#7FA9CC")
    grid = np.linspace(value.min(), value.max(), 300)
    ax.plot(grid, stats.gaussian_kde(value)(grid), color=PALETTE[0], lw=2.4)
    top = ax.get_ylim()[1]
    for x, text, color, ha in ((med, f"median {med:.0f} ", INK, "right"), (mean, f" mean {mean:.0f}", PALETTE[3], "left")):
        ax.axvline(x, color=color, lw=1.3, ls="--")
        ax.text(x, top * 1.02, text, color=color, ha=ha, weight="bold")
    ax.plot(value, np.full(len(value), -top * .02), "|", color=MUTED, ms=5, alpha=.4)
    ax.set(xlabel="Annual income, thousand (darker bins = middle 50%)", ylabel="Density", ylim=(-top * .04, top * 1.08))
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
