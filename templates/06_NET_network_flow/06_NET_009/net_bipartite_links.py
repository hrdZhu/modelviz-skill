"""二分网络关联图

用左右两列节点和连线展示两类对象之间的对应关系。

数据列（data/data.csv，示例为模拟数据）：left, right, affinity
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
    rng = np.random.default_rng(9)
    rows = [[f"Drug {chr(65 + i)}", t, round(rng.uniform(.3, 1), 2)] for i in range(7) for t in rng.choice(["EGFR", "TP53", "KRAS", "BRAF", "MTOR", "VEGFA", "CDK4", "PARP1", "JAK2"], rng.integers(1, 5), replace=False)]
    return pd.DataFrame(rows, columns=["left", "right", "affinity"])


def draw(data):
    left = data["left"].value_counts()
    right = data["right"].value_counts()
    y1 = {n: v for n, v in zip(sorted(left.index), np.linspace(0, 1, len(left)))}
    rank = data.assign(y=data["left"].map(y1)).groupby("right")["y"].mean().sort_values()  # barycentre ordering cuts crossings
    y2 = {n: v for n, v in zip(rank.index, np.linspace(0, 1, len(rank)))}
    hub = right.idxmax()
    fig, ax = canvas(f"{hub} is targeted by {right.max()} of {len(left)} drugs", "Line width = binding affinity; node size = number of links", (6.8, 5.2))
    for row in data.itertuples():
        hot = row.right == hub
        t = np.linspace(0, 1, 50)
        s = t * t * (3 - 2 * t)
        ax.plot(t, y1[row.left] + (y2[row.right] - y1[row.left]) * s, color=PALETTE[3] if hot else "#8FAAC2", lw=row.affinity ** 2 * 6, alpha=.75 if hot else .5, solid_capstyle="round")
    for nodes, x, count, color, side in ((y1, 0, left, PALETTE[0], -1), (y2, 1, right, PALETTE[2], 1)):
        for n, y in nodes.items():
            ax.scatter(x, y, s=80 + 90 * count[n], color=PALETTE[3] if n == hub else color, edgecolor="white", lw=1.5, zorder=3)
            ax.text(x, y, count[n], ha="center", va="center", size=8, color="white", weight="bold", zorder=4)
            ax.text(x + side * .07, y, n, ha="right" if side < 0 else "left", va="center", weight="bold" if n == hub else "normal")
    ax.set(xlim=(-.35, 1.35), ylim=(1.07, -.07))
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
