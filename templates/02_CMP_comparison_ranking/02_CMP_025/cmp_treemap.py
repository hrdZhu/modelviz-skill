"""矩形树图

用嵌套矩形面积展示层级结构中各部分的占比。

数据列（data/data.csv，示例为模拟数据）：group, item, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle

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
    items = {"Energy": [("Coal", 34), ("Oil", 21), ("Gas", 13), ("Wind", 9)], "Transport": [("Road", 26), ("Rail", 8), ("Air", 7)],
             "Industry": [("Steel", 18), ("Cement", 14), ("Glass", 4)], "Buildings": [("Heating", 11), ("Cooling", 7)]}
    return pd.DataFrame([[g, n, v] for g, block in items.items() for n, v in block], columns=["group", "item", "value"])


def split(values, x, y, w, h):
    """Recursive balanced slicing of a rectangle; returns one box per value."""
    if len(values) == 1:
        return [(x, y, w, h)]
    total = np.cumsum(values) / np.sum(values)
    cut = int(np.abs(total[:-1] - .5).argmin()) + 1
    f = total[cut - 1]
    if w >= h:
        return split(values[:cut], x, y, w * f, h) + split(values[cut:], x + w * f, y, w * (1 - f), h)
    return split(values[:cut], x, y + h * (1 - f), w, h * f) + split(values[cut:], x, y, w, h * (1 - f))


def draw(data):
    total = data.groupby("group")["value"].sum().sort_values(ascending=False)
    fig, ax = canvas("Energy supply is the largest emitter", "Tile area = share of national emissions", (7.4, 5))
    for i, (group, box) in enumerate(zip(total.index, split(total.tolist(), 0, 0, 1.5, 1))):
        part = data[data["group"] == group].sort_values("value", ascending=False)
        x, y, w, h = box
        ax.text(x + .012, y + h - .03, f"{group}  {total[group] / total.sum():.0%}", weight="bold", va="center", size=9)
        for j, (tile, name, v) in enumerate(zip(split(part["value"].tolist(), x, y, w, h - .06), part["item"], part["value"])):
            tx, ty, tw, th = tile
            ax.add_patch(Rectangle((tx, ty), tw, th, fc=PALETTE[i], alpha=1 - .16 * j, ec="white", lw=2.5))
            dark = INK if i == 1 or j > 2 else "white"
            ax.text(tx + tw / 2, ty + th / 2, f"{name}\n{v / total.sum():.0%}", ha="center", va="center", color=dark, size=8.5)
    ax.set(xlim=(0, 1.5), ylim=(0, 1))
    ax.axis("off")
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
