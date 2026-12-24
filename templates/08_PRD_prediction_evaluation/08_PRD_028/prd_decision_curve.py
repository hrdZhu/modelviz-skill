"""临床决策曲线图 DCA

用净获益随阈值概率的变化评价预测模型的实用价值。

数据列（data/data.csv，示例为模拟数据）：label, Clinical, Clinical + marker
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


def demo_data():
    rng = np.random.default_rng(28)
    a, b = rng.normal(size=(2, 1200))
    y = rng.binomial(1, 1 / (1 + np.exp(-(-1.3 + 1.1 * a + .9 * b))))
    return pd.DataFrame({"label": y, "Clinical": 1 / (1 + np.exp(-(-1.2 + 1.05 * a))), "Clinical + marker": 1 / (1 + np.exp(-(-1.3 + 1.1 * a + .9 * b)))}).round(5)


def draw(data):
    y, models = data["label"].to_numpy(), data.columns[1:]
    t = np.linspace(.01, .8, 160)
    odds = t / (1 - t)
    treat_all = y.mean() - (1 - y.mean()) * odds
    net = {m: np.array([((data[m] >= c) & (y == 1)).mean() - ((data[m] >= c) & (y == 0)).mean() * o for c, o in zip(t, odds)]) for m in models}
    lead = net[models[-1]]
    useful = lead > np.maximum(treat_all, 0) + .002
    fig, ax = canvas(f"The full model helps between {t[useful].min():.0%} and {t[useful].max():.0%} risk", "Net benefit against treating everyone or no one; shading = gain from the added marker", (7, 4.7))
    ax.fill_between(t, np.maximum(net[models[0]], np.maximum(treat_all, 0)), lead, where=lead > np.maximum(net[models[0]], np.maximum(treat_all, 0)), color=PALETTE[2], alpha=.18, lw=0)
    ax.plot(t, treat_all, color=MUTED, lw=1.5, ls="--", label="Treat all")
    ax.axhline(0, color=INK, lw=1.2, label="Treat none")
    for m, color in zip(models, (PALETTE[1], PALETTE[2])):
        ax.plot(t, net[m], color=color, lw=2.2, label=m)
    ax.set(ylim=(-.05, y.mean() * 1.12), xlim=(0, .8), xlabel="Threshold probability", ylabel="Net benefit")
    ax.legend(loc="upper right")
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
