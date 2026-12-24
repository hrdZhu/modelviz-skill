"""自由组合南丁格尔玫瑰图

用多组南丁格尔玫瑰图展示类别占比或数值在多个对象中的径向分布。

数据列（data/data.csv，示例为模拟数据）：zone, crop, area
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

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
    rng = np.random.default_rng(9)
    crops = ["Rice", "Wheat", "Maize", "Soy", "Cotton", "Rape", "Tea", "Fruit", "Potato", "Sugar", "Tobacco", "Hemp"]
    return pd.DataFrame([[f"Zone {z}", c, v] for z in "ABCDEFGHI" for c, v in zip(crops, rng.gamma(3.2, 9, 12) + 8)], columns=["zone", "crop", "area"]).round(1)


def draw(data):
    table = data.pivot(index="zone", columns="crop", values="area")[data["crop"].unique()]
    n = table.shape[1]
    tones = ["#5B2A86", "#8E3B9E", "#C2456B", "#E3664F", "#F08A3C", "#F5B948", "#C9CF5C", "#77BE7B", "#35A28F", "#2B86A8", "#2F62A3", "#363B7C"]
    rows = int(np.ceil(len(table) / 3))
    fig, axes = canvas(f"{table.sum().idxmax()} covers the largest area over {len(table)} zones", "Outer sectors: planted area per crop, longest first; inner ring: share of the zone; labels = 10³ ha", (8.6, 8.6), nrows=rows, ncols=3, subplot_kw={"projection": "polar"}, gridspec_kw={"wspace": 0, "hspace": 0})
    top = table.to_numpy().max()
    for ax, (zone, row) in zip(axes.flat, table.iterrows()):
        order, sweep = np.argsort(-row.to_numpy()), 1.72 * np.pi
        value, colour = row.to_numpy()[order], [tones[k] for k in order]
        width = sweep / n
        at = np.pi / 2 - width * (np.arange(n) + .5)
        ax.bar(at, top, width, bottom=.74 * top, color="#F3F5F7", edgecolor="white", lw=.8)
        ax.bar(at, value, width, bottom=.74 * top, color=colour, edgecolor="white", lw=.8)
        share = np.r_[0, value.cumsum()] / value.sum() * sweep
        ax.bar(np.pi / 2 - (share[:-1] + share[1:]) / 2, .2 * top, np.diff(share), bottom=.5 * top, color=colour, edgecolor="white", lw=.5)
        for a, v, k in zip(at, value, order):
            wedge_text(ax, a, .74 * top + v + .04 * top, f"{table.columns[k]} {v:.0f}", size=6.5)
        ax.text(0, 0, f"{zone}\n{value.sum():.0f}", ha="center", va="center", weight="bold", size=8)
        ax.set_ylim(0, 1.98 * top)
        ax.axis("off")
    for ax in axes.flat[len(table):]:
        ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=k) for c, k in zip(tones, table)], loc="outside lower center", ncols=6, columnspacing=1.2)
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
