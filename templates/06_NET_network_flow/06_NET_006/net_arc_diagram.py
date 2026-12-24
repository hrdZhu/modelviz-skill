"""弧线连接图

把节点排成一行，用弧线高度和粗细展示连接跨度与强度。

数据列（data/data.csv，示例为模拟数据）：source, target, weight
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
    rng = np.random.default_rng(6)
    names = [f"Ch{i + 1}" for i in range(18)]
    rows = [[names[a], names[b], int(rng.integers(1, 12))] for a in range(18) for b in range(a + 1, 18) if rng.random() < .5 * np.exp(-(b - a) / 5) + .03]
    return pd.DataFrame(rows, columns=["source", "target", "weight"])


def draw(data):
    names = sorted(pd.unique(data[["source", "target"]].to_numpy().ravel()), key=lambda s: int("".join(filter(str.isdigit, s)) or 0))
    x = {n: i for i, n in enumerate(names)}
    data = data.assign(span=(data["source"].map(x) - data["target"].map(x)).abs())
    strength = data.groupby("source")["weight"].sum().add(data.groupby("target")["weight"].sum(), fill_value=0)
    cut = data["span"].quantile(.8)
    fig, ax = canvas("Most links join neighbouring chapters", f"Arc height = distance between items, width = co-occurrence; orange arcs span more than {cut:.0f} chapters", (8.2, 4.4))
    turn = np.linspace(0, np.pi, 60)
    for row in data.sort_values("span").itertuples():
        a, b = x[row.source], x[row.target]
        far = row.span > cut
        ax.plot((a + b) / 2 + (b - a) / 2 * np.cos(turn), row.span / 2 * np.sin(turn), color=PALETTE[1] if far else PALETTE[0], alpha=.85 if far else .4, lw=.4 + row.weight * .3)
    ax.scatter(range(len(names)), [0] * len(names), s=strength.reindex(names).fillna(0) * 6 + 20, color=INK, edgecolor="white", zorder=3)
    for n, i in x.items():
        ax.text(i, -.9, n, ha="center", va="top", size=8.5)
    ax.set(xlim=(-1, len(names)), ylim=(-1.8, data["span"].max() / 2 * 1.05))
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
