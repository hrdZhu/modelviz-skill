"""径向棒棒糖图

用极坐标棒棒糖展示大量类别的数值并按组分区。

数据列（data/data.csv，示例为模拟数据）：group, item, value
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


def wedge_text(ax, angle, radius, text, **style):
    """Label on a polar axis, rotated to stay readable (angle in radians, zero at the right)."""
    degree = np.degrees(angle) % 360
    flip = 90 < degree < 270
    ax.text(angle, radius, text, rotation=degree + 180 * flip, rotation_mode="anchor",
            ha="right" if flip else "left", va="center", **style)


def demo_data():
    rng = np.random.default_rng(19)
    rows = [[g, f"{g[0]}{i + 1}", rng.gamma(5, 9)] for g, n in (("Cereal", 11), ("Legume", 9), ("Vegetable", 12)) for i in range(n)]
    return pd.DataFrame(rows, columns=["group", "item", "value"]).round(1)


def draw(data):
    data = data.sort_values(["group", "value"], ascending=[True, False]).reset_index(drop=True)
    code = pd.factorize(data["group"])[0]
    slots, hole = len(data) + 2 * (code.max() + 1), data["value"].max() * .45
    angle = np.pi / 2 - 2 * np.pi * (np.arange(len(data)) + 2 * code + 1) / slots
    fig, ax = canvas("Variety yields by crop family", "Radius = yield index; dotted rings mark 25-unit steps", (6.2, 6.4), subplot_kw={"projection": "polar"})
    turn = np.linspace(0, 2 * np.pi, 200)
    for level in np.arange(0, data["value"].max() + 1, 25):
        ax.plot(turn, np.full(200, hole + level), color="#CBD3DB", lw=.8, ls=":")
        ax.text(np.pi / 2, hole + level, f"{level:.0f}", size=7, color=MUTED, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": .6})
    for i, (a, v, c) in enumerate(zip(angle, data["value"], code)):
        ax.plot([a, a], [hole, hole + v], color=PALETTE[c], lw=2)
        ax.scatter(a, hole + v, s=64, color=PALETTE[c], edgecolor="white", zorder=3)
        wedge_text(ax, a, hole + v + 5, data["item"][i], size=7.5)
    for c, name in enumerate(data["group"].unique()):
        mid = angle[code == c].mean()
        ax.text(mid, hole * .55, name, ha="center", va="center", color=PALETTE[c], weight="bold")
    ax.set_ylim(0, hole + data["value"].max() * 1.15)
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
