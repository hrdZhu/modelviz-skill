"""DEA 效率前沿图

用数据包络前沿展示决策单元的相对效率与改进方向。

数据列（data/data.csv，示例为模拟数据）：unit, input, output
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linprog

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


def demo_data():
    rng = np.random.default_rng(13)
    x = rng.uniform(2, 14, 18)
    return pd.DataFrame({"unit": [f"U{i + 1}" for i in range(18)], "input": x, "output": 9 * np.sqrt(x) * rng.uniform(.5, 1, 18)}).round(2)


def draw(data):
    x, y = data["input"].to_numpy(), data["output"].to_numpy()

    def efficiency(k):
        """Input-oriented BCC model solved as a linear programme."""
        result = linprog(np.r_[1, np.zeros(len(x))], A_ub=[np.r_[-x[k], x], np.r_[0, -y]], b_ub=[0, -y[k]],
                         A_eq=[np.r_[0, np.ones(len(x))]], b_eq=[1], bounds=[(0, None)] * (len(x) + 1))
        return result.fun

    theta = np.array([efficiency(k) for k in range(len(x))])
    best = np.flatnonzero(theta > .9999)
    edge = best[np.argsort(x[best])]
    fig, ax = canvas(f"{len(best)} of {len(x)} units sit on the frontier", "Input-oriented DEA, variable returns; arrows show the input cut each unit needs", (6.8, 4.8))
    line_x, line_y = np.r_[x[edge[0]], x[edge], x.max() * 1.08], np.r_[0, y[edge], y[edge[-1]]]
    ax.fill_between(line_x, line_y, color=PALETTE[2], alpha=.08, lw=0)
    ax.plot(line_x, line_y, color=PALETTE[2], lw=2.2)
    for k in np.setdiff1d(np.arange(len(x)), best):
        ax.annotate("", (theta[k] * x[k], y[k]), (x[k], y[k]), arrowprops={"arrowstyle": "->", "color": "#A9B4BF", "lw": 1})
    dots = ax.scatter(x, y, c=theta, cmap=SEQ, vmin=.2, vmax=1, s=70, edgecolor=INK, lw=.7, zorder=3)
    for k in range(len(x)):
        ax.annotate(data["unit"][k], (x[k], y[k]), (5, 5), textcoords="offset points", size=8, weight="bold" if k in best else "normal")
    ax.set(xlabel="Input", ylabel="Output", ylim=(0, None))
    scale_bar(fig, dots, ax, "Efficiency θ")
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
