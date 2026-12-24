"""三元图

用三元散点图展示三个组成部分之和固定时的比例结构与分布。

数据列（data/data.csv，示例为模拟数据）：group, sand, silt, clay, carbon
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Polygon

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
    rng = np.random.default_rng(2)
    rows = []
    for name, alpha in (("Topsoil", (6, 3, 2)), ("Subsoil", (2.5, 4, 5)), ("Sediment", (2, 8, 2))):
        for part in rng.dirichlet(alpha, 28):
            rows.append([name, *part, part[1] * 60 + rng.uniform(5, 40)])
    return pd.DataFrame(rows, columns=["group", "sand", "silt", "clay", "carbon"]).round(4)


def draw(data):
    parts = ["sand", "silt", "clay"]
    corner = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]])

    def place(shares):
        shares = np.asarray(shares, float)
        return shares / shares.sum(-1, keepdims=True) @ corner

    fig, ax = canvas("Texture separates soil layers", "Ternary composition; marker area encodes organic carbon", (6.4, 5.6))
    ax.add_patch(Polygon(corner, facecolor="#F6F8FA", edgecolor=INK, lw=1.2))
    for level in (.2, .4, .6, .8):
        for axis in range(3):
            ends = np.zeros((2, 3))
            ends[:, axis] = level
            ends[0, (axis + 1) % 3] = ends[1, (axis + 2) % 3] = 1 - level
            line = place(ends)
            ax.plot(*line.T, color="white", lw=1.6, zorder=1)
            tip = line[1]
            ax.text(*(tip + (tip - corner.mean(0)) * .06), f"{level:.0%}", size=7.5, color=MUTED, ha="center", va="center")
    for i, (name, block) in enumerate(data.groupby("group", sort=False)):
        xy = place(block[parts])
        ax.scatter(*xy.T, s=block["carbon"] * 1.5, color=PALETTE[i], alpha=.7, edgecolor="white", label=name, zorder=3)
        ax.scatter(*place(block[parts].mean()), marker="X", s=130, color=PALETTE[i], edgecolor=INK, zorder=4)
    for point, name, shift in zip(corner, parts, ((-.02, -.07), (.02, -.07), (0, .05))):
        ax.text(*(point + shift), name.capitalize(), weight="bold", ha="center")
    ax.set(aspect="equal", xlim=(-.1, 1.1), ylim=(-.1, .95))
    ax.axis("off")
    ax.legend(loc="upper left", title="X = group mean")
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
