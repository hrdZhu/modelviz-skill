"""PROMETHEE 净流量图

用正流、负流和净流展示级别优先关系评价排序。

数据列（data/data.csv，示例为模拟数据）：Yield, Stability, Quality, Water saving, Profit, option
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(19)
    return pd.DataFrame(rng.uniform(20, 95, (8, 5)), columns=["Yield", "Stability", "Quality", "Water saving", "Profit"]).round(1).assign(option=[f"Crop {i + 1}" for i in range(8)])


def draw(data):
    score = data.set_index("option")
    value, scale = score.to_numpy(float), score.std().to_numpy()
    gap = value[:, None] - value[None]
    prefer = np.where(gap > 0, 1 - np.exp(-gap ** 2 / (2 * scale ** 2)), 0).mean(2)
    n = len(value)
    out, into = prefer.sum(1) / (n - 1), prefer.sum(0) / (n - 1)
    order = np.argsort(into - out)
    names = score.index[order]
    fig, (left, right) = canvas(f"{names[0]} outranks the alternatives", "PROMETHEE II with a Gaussian preference function and equal weights", (8.6, 4.6), ncols=2, width_ratios=[1, 1.1])
    y = np.arange(n)
    left.barh(y, out[order], height=.56, color=PALETTE[2], label="Leaving flow")
    left.barh(y, -into[order], height=.56, color="#E0A79B", label="Entering flow")
    left.scatter((out - into)[order], y, s=60, color=INK, zorder=3, label="Net flow")
    left.axvline(0, color=INK, lw=.9)
    left.set(yticks=y, yticklabels=names, ylim=(n - .5, -.5), xlabel="Flow")
    left.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, handlelength=1, columnspacing=.8)
    mesh = right.imshow(prefer[np.ix_(order, order)], cmap=SEQ)
    right.set(xticks=y, xticklabels=[s.split()[-1] for s in names], yticks=y, yticklabels=names)
    right.tick_params(length=0)
    panel(right, "Preference of row over column")
    scale_bar(fig, mesh, right, "π(a, b)")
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
