"""贝叶斯后验分布图

用先验、后验和最高密度区间展示贝叶斯参数估计。

数据列（data/data.csv，示例为模拟数据）：stage, success, trials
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
    return pd.DataFrame({"stage": ["Pilot", "Phase 1", "Phase 2"], "success": [7, 21, 88], "trials": [12, 34, 130]})


def draw(data):
    grid = np.linspace(0, 1, 1000)
    a, b, target = 2.0, 2.0, .5
    fig, axes = canvas("Evidence sharpens with every trial", "Beta-binomial updating; bar = 95% highest-density interval; dashed = belief before the stage", (6.6, 5.6), nrows=len(data), sharex=True)
    for i, (ax, row) in enumerate(zip(axes, data.itertuples())):
        prior = stats.beta(a, b).pdf(grid)
        a, b = a + row.success, b + row.trials - row.success
        post = stats.beta(a, b)
        d = post.pdf(grid)
        cut = np.sort(d)[::-1]
        keep = d >= cut[np.searchsorted(cut.cumsum() / cut.sum(), .95)]
        low, high = grid[keep][[0, -1]]
        ax.fill_between(grid, d, color=PALETTE[0], alpha=.14, lw=0)
        ax.fill_between(grid, d, where=keep, color=PALETTE[0], alpha=.35, lw=0)
        ax.plot(grid, d, color=PALETTE[0])
        ax.plot(grid, prior, color=MUTED, lw=1.2, ls="--")
        ax.plot([low, high], [0, 0], color=INK, lw=5, solid_capstyle="butt")
        ax.axvline(target, color=PALETTE[3], lw=1)
        ax.text(.01, .9, f"{row.stage}: {row.success}/{row.trials}", transform=ax.transAxes, weight="bold", va="top")
        ax.text(.01, .7, f"HDI [{low:.2f}, {high:.2f}]\nP(θ > {target:g}) = {post.sf(target):.3f}", transform=ax.transAxes, va="top", size=8.5, color=MUTED)
        ax.set(yticks=[], xlim=(0, 1))
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Success probability θ")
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
