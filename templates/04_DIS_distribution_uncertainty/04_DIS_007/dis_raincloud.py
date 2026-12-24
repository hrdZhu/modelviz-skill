"""雨云图

用半小提琴、箱线和散点同时展示分布形态、统计量与原始数据。

数据列（data/data.csv，示例为模拟数据）：condition, reaction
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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    rng = np.random.default_rng(7)
    rows = [[g, v] for g, block in (("Baseline", rng.normal(420, 45, 80)), ("Caffeine", rng.normal(372, 38, 80)),
                                    ("Sleep loss", np.r_[rng.normal(455, 35, 50), rng.normal(560, 25, 30)])) for v in block]
    return pd.DataFrame(rows, columns=["condition", "reaction"]).round(1)


def draw(data):
    groups = data["condition"].unique()
    fig, ax = canvas("Sleep loss creates a second, slower group", "Reaction time, ms: density above, quartile box and every participant below", (7, 4.8))
    grid = np.linspace(data["reaction"].min() - 110, data["reaction"].max() + 40, 300)
    for i, g in enumerate(groups):
        y, value, color = len(groups) - 1 - i, data.loc[data["condition"] == g, "reaction"].to_numpy(), PALETTE[i]
        d = stats.gaussian_kde(value, .3)(grid)
        ax.fill_between(grid, y + .1, y + .1 + .62 * d / d.max(), color=color, alpha=.6, lw=0)
        q = np.percentile(value, [25, 50, 75])
        ax.plot(q[[0, 2]], [y, y], color=color, lw=9, solid_capstyle="butt", alpha=.55)
        ax.plot([value.min(), value.max()], [y, y], color=color, lw=1.2)
        ax.scatter(q[1], y, s=60, color="white", edgecolor=color, lw=2, zorder=3)
        ax.scatter(value, y - .19 + swarm(value, 40, .08), s=11, color=color, alpha=.7, lw=0)
        ax.text(grid[0], y + .25, g, weight="bold")
        ax.text(grid[0], y + .08, f"median {q[1]:.0f}", color=MUTED, size=8)
    ax.set(yticks=[], xlabel="Reaction time, ms")
    ax.spines["left"].set_visible(False)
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
