"""旭日层级图

用同心圆环展示多层级分类的占比结构。

数据列（data/data.csv，示例为模拟数据）：parent, child, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Wedge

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
    tree = {"Land": {"Forest": 31, "Crop": 22, "Grass": 14, "Urban": 6}, "Water": {"River": 5, "Lake": 7, "Reservoir": 3},
            "Bare": {"Desert": 8, "Rock": 4}}
    return pd.DataFrame([[a, b, v] for a, kids in tree.items() for b, v in kids.items()], columns=["parent", "child", "value"])


def draw(data):
    parent = data.groupby("parent")["value"].sum().sort_values(ascending=False)
    total, start = parent.sum(), 90.0
    fig, ax = canvas("Forest and cropland cover half the basin", "Inner ring = land class, outer ring = subclass", (6, 6))

    def slice_(r0, r1, a0, a1, color, alpha, text, size):
        ax.add_patch(Wedge((0, 0), r1, a1, a0, width=r1 - r0, fc=color, alpha=alpha, ec="white", lw=2))
        mid, r = np.radians((a0 + a1) / 2), (r0 + r1) / 2
        if a0 - a1 > 9:
            deg = np.degrees(mid) % 360
            turn = deg - 90 if deg < 180 else deg + 90
            ax.text(r * np.cos(mid), r * np.sin(mid), text, ha="center", va="center", rotation=turn, size=size,
                    color="white" if alpha > .7 and color != PALETTE[1] else INK)

    for i, (name, value) in enumerate(parent.items()):
        stop = start - 360 * value / total
        slice_(.42, .75, start, stop, PALETTE[[2, 0, 1][i % 3]], 1, f"{name}\n{value / total:.0%}", 9.5)
        inner = start
        for row in data[data["parent"] == name].sort_values("value", ascending=False).itertuples():
            edge = inner - 360 * row.value / total
            slice_(.77, 1.12, inner, edge, PALETTE[[2, 0, 1][i % 3]], .45, f"{row.child}\n{row.value / total:.0%}", 8)
            inner = edge
        start = stop
    ax.text(0, 0, f"{total}\nkm²", ha="center", va="center", size=13, weight="bold")
    ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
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
