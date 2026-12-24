"""流动趋势百分比堆叠图

用流动式百分比堆叠面积图展示分类组成在不同端口或阶段间的变化。

数据列（data/data.csv，示例为模拟数据）：stage, component, amount
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ribbon(ax, x0, x1, low0, high0, low1, high1, color, alpha=0.45):
    """Smooth horizontal band joining two vertical intervals."""
    t = np.linspace(0, 1, 50)
    s = t * t * (3 - 2 * t)
    ax.fill_between(x0 + (x1 - x0) * t, low0 + (low1 - low0) * s, high0 + (high1 - high0) * s,
                    color=color, alpha=alpha, lw=0)


def demo_data():
    rng = np.random.default_rng(4)
    kinds, level = ["Coal", "Oil", "Gas", "Nuclear", "Renewable"], np.array([46., 22, 14, 9, 9])
    rows = []
    for year in (2000, 2005, 2010, 2015, 2020, 2025):
        rows += [[year, k, v] for k, v in zip(kinds, level)]
        level = level * [.86, .95, 1.05, 1.02, 1.42] * rng.uniform(.95, 1.05, 5)
    return pd.DataFrame(rows, columns=["stage", "component", "amount"]).round(2)


def draw(data):
    wide = data.pivot(index="stage", columns="component", values="amount")[data["component"].unique()]
    share = wide.div(wide.sum(axis=1), axis=0) * 100
    top = share.cumsum(axis=1).to_numpy()
    low = top - share.to_numpy()
    fig, ax = canvas("Renewables displace coal over 25 years", "Share of primary energy at each milestone, %", (7.4, 4.6))
    half = .17
    for k, name in enumerate(share):
        for i in range(len(share)):
            ax.bar(i, share.iloc[i, k], bottom=low[i, k], width=2 * half, color=PALETTE[k])
            if share.iloc[i, k] > 6:
                ax.text(i, (low[i, k] + top[i, k]) / 2, f"{share.iloc[i, k]:.0f}", ha="center", va="center",
                        size=8, color=INK if k == 1 else "white")
            if i:
                ribbon(ax, i - 1 + half, i - half, low[i - 1, k], top[i - 1, k], low[i, k], top[i, k], PALETTE[k], .28)
        ax.text(len(share) - 1 + half + .06, (low[-1, k] + top[-1, k]) / 2, name, va="center", weight="bold", size=9)
    ax.hlines(top[:, :-1].ravel(), np.repeat(np.arange(len(share)) - half, top.shape[1] - 1),
              np.repeat(np.arange(len(share)) + half, top.shape[1] - 1), color="white", lw=1.5)
    ax.set(xticks=range(len(share)), xticklabels=share.index, yticks=[], ylim=(0, 100), xlim=(-.3, len(share) - .2))
    bare(ax)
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
