"""冰柱层级分解图

用逐层向右细分的矩形展示指标或成本的层级分解。

数据列（data/data.csv，示例为模拟数据）：level_1, level_2, level_3, value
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
    rows = [("Capital", "Equipment", "Turbine", 26), ("Capital", "Equipment", "Tower", 14), ("Capital", "Civil", "Foundation", 9),
            ("Capital", "Civil", "Roads", 5), ("Operation", "Labour", "Crew", 11), ("Operation", "Labour", "Training", 3),
            ("Operation", "Parts", "Gearbox", 8), ("Operation", "Parts", "Blades", 6), ("Finance", "Interest", "Loans", 13), ("Finance", "Tax", "Levies", 5)]
    return pd.DataFrame(rows, columns=["level_1", "level_2", "level_3", "value"])


def draw(data):
    levels = [c for c in data if c.startswith("level_")]
    total, top = data["value"].sum(), pd.factorize(data[levels[0]])[0]
    fig, ax = canvas("Turbines are the largest single cost", "Left to right: cost class, group, item; height = share of life-cycle cost", (7.4, 5))
    end = data["value"].cumsum().to_numpy()
    start = end - data["value"].to_numpy()
    for depth in range(len(levels)):
        path = data[levels[:depth + 1]].agg("/".join, axis=1)
        for name in path.unique():
            here = np.flatnonzero(path == name)
            y0, y1 = start[here[0]], end[here[-1]]
            alpha = (1, .62, .34)[min(depth, 2)]
            ax.add_patch(Rectangle((depth, y0), 1, y1 - y0, fc=PALETTE[top[here[0]]], alpha=alpha, ec="white", lw=2.5))
            ax.text(depth + .04, (y0 + y1) / 2, f"{name.split('/')[-1]}  {(y1 - y0) / total:.0%}", va="center",
                    color="white" if depth == 0 and top[here[0]] != 1 else INK, weight="bold" if depth == 0 else "normal")
    ax.set(xlim=(0, len(levels)), ylim=(total, 0))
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
