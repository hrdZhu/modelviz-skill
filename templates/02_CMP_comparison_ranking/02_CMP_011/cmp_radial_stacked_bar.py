"""径向堆叠图

用径向堆叠条形图展示多类别在多个对象中的分层组成。

数据列（data/data.csv，示例为模拟数据）：block, item, kind, value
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
    rng = np.random.default_rng(11)
    rows = []
    for g, block in enumerate(["Asia", "Europe", "Africa", "America"]):
        for i in range(7):
            for kind, v in zip(["Water", "Energy", "Food"], rng.gamma((4, 3, 2), 5)):
                rows.append([block, f"{block[:2].upper()}{i + 1}", kind, v])
    return pd.DataFrame(rows, columns=["block", "item", "kind", "value"]).round(2)


def draw(data):
    wide = data.pivot_table(index=["block", "item"], columns="kind", values="value", sort=False)
    wide["sum"] = wide.sum(axis=1)
    wide = wide.sort_values(["block", "sum"], ascending=[True, False])
    kinds, blocks = [c for c in wide if c != "sum"], wide.index.get_level_values(0)
    slots = len(wide) + 2 * blocks.nunique()
    position = np.arange(len(wide)) + 2 * pd.factorize(blocks)[0]
    angle = np.pi / 2 - 2 * np.pi * (position + .5) / slots
    hole = wide["sum"].max() * .55
    fig, ax = canvas("Resource footprint of 28 countries", "Stacked index by resource, sorted within continents", (6.6, 6.8),
                     subplot_kw={"projection": "polar"})
    base = np.full(len(wide), hole)
    for k, kind in enumerate(kinds):
        ax.bar(angle, wide[kind], bottom=base, width=2 * np.pi / slots * .86, color=PALETTE[k], label=kind)
        base += wide[kind].to_numpy()
    for a, r, (_, item) in zip(angle, base, wide.index):
        wedge_text(ax, a, r + 2, item, size=7.5)
    for block in blocks.unique():
        span = angle[blocks == block]
        ax.plot(np.linspace(span[0], span[-1], 30), [hole * .93] * 30, color=INK, lw=1.6)
        ax.text(span.mean(), hole * .68, block, ha="center", va="center", weight="bold", size=9)
    ax.set_ylim(0, base.max() * 1.12)
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.05), ncols=3)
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
