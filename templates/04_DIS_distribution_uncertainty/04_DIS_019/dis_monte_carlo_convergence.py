"""蒙特卡洛收敛图

用多条独立链的累计均值和误差带展示蒙特卡洛估计收敛。

数据列（data/data.csv，示例为模拟数据）：run_1, run_2, run_3, run_4, run_5, run_6, run_7, run_8, run_9, run_10, run_11, run_12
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
    rng = np.random.default_rng(19)
    xy = rng.uniform(-1, 1, (2, 12, 4000))
    inside = 4 * ((xy ** 2).sum(0) < 1)
    return pd.DataFrame(inside.T, columns=[f"run_{i + 1}" for i in range(12)])


def draw(data):
    n = np.arange(1, len(data) + 1)
    mean = data.cumsum().to_numpy() / n[:, None]
    final, sigma = data.to_numpy().mean(), data.to_numpy().std()
    show = np.unique(np.geomspace(10, len(n), 400).astype(int)) - 1
    fig, ax = canvas(f"The estimate settles at {final:.3f}", "Running mean of 12 independent chains; bands = ±1.96 σ/√n around the pooled mean", (7, 4.5))
    for k, alpha in ((1.96, .16), (1, .16)):
        ax.fill_between(n[show], final - k * sigma / np.sqrt(n[show]), final + k * sigma / np.sqrt(n[show]), color=PALETTE[1], alpha=alpha, lw=0)
    ax.plot(n[show], mean[show], color=PALETTE[0], lw=.9, alpha=.6)
    ax.axhline(final, color=INK, lw=1.2, ls="--")
    need = int(np.ceil((1.96 * sigma / (.02 * final)) ** 2))
    if need < len(n):
        ax.axvline(need, color=PALETTE[3], lw=1, ls=":")
        ax.text(need * 1.06, final + sigma * .55, f"±2% precision\nat n = {need:,}", color=PALETTE[3], size=8.5)
    ax.set(xscale="log", xlim=(10, len(n)), ylim=(final - sigma * .7, final + sigma * .7), xlabel="Number of simulations", ylabel="Estimate")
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
