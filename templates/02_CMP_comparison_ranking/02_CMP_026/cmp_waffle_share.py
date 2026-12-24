"""华夫饼占比图

用 10×10 方格直观展示各类别占比，避免扇形角度误读。

数据列（data/data.csv，示例为模拟数据）：scenario, source, share
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch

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
    return pd.DataFrame({"scenario": np.repeat(["Baseline", "Moderate", "Ambitious"], 4),
                         "source": ["Fossil", "Nuclear", "Hydro", "Wind & solar"] * 3,
                         "share": [68, 6, 14, 12, 47, 9, 15, 29, 21, 12, 16, 51]})


def draw(data):
    names, kinds = data["scenario"].unique(), data["source"].unique()
    colors = [MUTED, PALETTE[1], PALETTE[7], PALETTE[2]]
    fig, axes = canvas("Wind and solar reach half of supply", "Each square = 1% of electricity generation", (8.2, 4.1), ncols=len(names))
    for ax, name in zip(axes, names):
        share = data[data["scenario"] == name].set_index("source")["share"].reindex(kinds)
        exact = share / share.sum() * 100
        cells = np.floor(exact).astype(int)
        for k in (exact - cells).sort_values(ascending=False).index[:100 - cells.sum()]:
            cells[k] += 1
        label = np.repeat(np.arange(len(kinds)), cells)
        for i, k in enumerate(label):
            ax.add_patch(FancyBboxPatch((i % 10 + .12, i // 10 + .12), .76, .76, boxstyle="round,pad=0,rounding_size=.16",
                                        fc=colors[k], lw=0))
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
        ax.axis("off")
        ax.set_title(name, loc="left", weight="bold", size=10)
        ax.text(0, -.9, f"{kinds[-1]}: {cells.iloc[-1]}%", weight="bold")
    fig.legend(handles=[Patch(color=c, label=k) for c, k in zip(colors, kinds)], loc="outside lower left", ncols=4)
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
