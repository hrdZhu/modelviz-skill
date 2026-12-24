"""象限迁移箭头图

用箭头展示各对象在两个指标平面上的位置迁移。

数据列（data/data.csv，示例为模拟数据）：item, x0, y0, x1, y1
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
    rng = np.random.default_rng(18)
    x, y = rng.uniform(15, 80, (2, 14))
    return pd.DataFrame({"item": [f"R{i + 1}" for i in range(14)], "x0": x, "y0": y, "x1": x + rng.normal(7, 8, 14), "y1": y + rng.normal(6, 9, 14)}).round(1)


def draw(data):
    cx, cy = data[["x0", "x1"]].to_numpy().mean(), data[["y0", "y1"]].to_numpy().mean()
    both = (data["x1"] > data["x0"]) & (data["y1"] > data["y0"])
    fig, ax = canvas(f"{both.sum()} of {len(data)} regions improved on both axes", "Arrows run from 2015 to 2025; lines mark the pooled means", (6.2, 5.6))
    ax.axvline(cx, color=MUTED, lw=.9, ls="--")
    ax.axhline(cy, color=MUTED, lw=.9, ls="--")
    for good, row in zip(both, data.itertuples()):
        color = PALETTE[2] if good else PALETTE[3] if row.x1 < row.x0 and row.y1 < row.y0 else "#93A1AE"
        ax.annotate("", (row.x1, row.y1), (row.x0, row.y0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 0})
        ax.scatter([row.x0, row.x1], [row.y0, row.y1], s=[22, 0], color=color)
        ax.text(row.x1 + .8, row.y1 + .8, row.item, size=8)
    for x, y, text, ha, va in ((.99, .99, "Leading", "right", "top"), (.01, .99, "Green first", "left", "top"),
                               (.01, .01, "Lagging", "left", "bottom"), (.99, .01, "Growth first", "right", "bottom")):
        ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color=MUTED, style="italic")
    ax.margins(.08)
    ax.set(xlabel="Economic index", ylabel="Environmental index")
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
