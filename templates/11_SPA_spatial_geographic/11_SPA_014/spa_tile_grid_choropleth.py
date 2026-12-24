"""瓦片网格分级统计图

用等面积方格代表行政单元展示分级数值与趋势。

数据列（data/data.csv，示例为模拟数据）：code, row, col, year, index
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(13)
    layout = ["....AB..", "..CDEFG.", ".HIJKLMN", ".OPQRSTU", "..VWXYZ.", "...abc.."]
    rows = []
    for r, line in enumerate(layout):
        for c, ch in enumerate(line):
            if ch != ".":
                level, slope = 40 + 5 * c - 2 * r + rng.normal(0, 4), .6 * c - 1.2 + rng.normal(0, .8)
                rows += [[f"{ch.upper()}{'2' if ch.islower() else '1'}", r, c, 2015 + t, level + slope * t + rng.normal(0, 1.4)] for t in range(9)]
    return pd.DataFrame(rows, columns=["code", "row", "col", "year", "index"]).round(2)


def draw(data):
    last = data[data["year"] == data["year"].max()].set_index("code")
    level = pd.qcut(last["index"], 5, labels=False)
    edge = np.quantile(last["index"], np.linspace(0, 1, 6))
    shades = SEQ(np.linspace(.06, 1, 5))
    fig, ax = canvas("Eastern units score higher and are still rising", f"Equal-size tile per unit; shade = quintile in {data['year'].max()}, line = change since {data['year'].min()}", (7.6, 5.9))
    for code, d in data.groupby("code"):
        r, c, v = d["row"].iloc[0], d["col"].iloc[0], d["index"].to_numpy()
        shade = shades[level[code]]
        ink = ink_on(shade)
        ax.add_patch(FancyBboxPatch((c - .45, r - .45), .9, .9, boxstyle="round,pad=0,rounding_size=.08", fc=shade, ec="none"))
        ax.text(c - .37, r - .26, code, va="center", weight="bold", color=ink)
        ax.text(c + .37, r - .26, f"{v[-1]:.0f}", ha="right", va="center", color=ink)
        s = (v - v.min()) / max(np.ptp(v), 1e-9)
        ax.plot(c - .36 + .72 * np.arange(len(v)) / (len(v) - 1), r + .34 - .36 * s, color=ink, lw=1.4)
        ax.scatter(c + .36, r + .34 - .36 * s[-1], s=12, color=PALETTE[1], zorder=3)
    ax.set(xlim=(data["col"].min() - .55, data["col"].max() + .55), ylim=(data["row"].max() + .55, -.55), aspect="equal")
    ax.set_axis_off()
    fig.legend(handles=[Patch(color=shades[k], label=f"{edge[k]:.0f}–{edge[k + 1]:.0f}") for k in range(5)], loc="outside lower center", ncols=5, title="Index", title_fontsize=8.5)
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
