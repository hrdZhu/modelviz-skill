"""六边形密度地图

用六边形分箱展示大量空间点的密度与核心区域。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(9)
    core = [(3000, (0, 0), 2.2), (1500, (7, 3), 1.3), (900, (-6, 5), 1.6), (1500, (1, 0), 6)]
    P = np.vstack([rng.normal(c, s, (n, 2)) for n, c, s in core])
    return pd.DataFrame(P, columns=["x", "y"]).round(3)


def draw(data):
    fig, ax = canvas("", "Trips per hexagon on a log scale; ringed cells together hold half of all trips", (7, 5.7))
    span = data.quantile([.002, .998])
    extent = [span["x"].iloc[0], span["x"].iloc[1], span["y"].iloc[0], span["y"].iloc[1]]
    n = 30
    hexes = ax.hexbin(data["x"], data["y"], gridsize=n, extent=extent, cmap=SEQ, norm=LogNorm(), mincnt=1, lw=1.2, edgecolor="white")
    count, at = hexes.get_array(), hexes.get_offsets()
    order = np.argsort(-count)
    need = np.searchsorted(count[order].cumsum(), count.sum() / 2) + 1
    path = hexes.get_paths()[0].vertices
    for i in order[:need]:
        ax.add_patch(Polygon(path * .92 + at[i], fill=False, ec=PALETTE[1], lw=1.4))
    fig.texts[0].set_text(f"Half of all trips start in {need / len(count):.0%} of the occupied cells")
    step = (extent[1] - extent[0]) / 5
    bar = float(f"{step:.0e}")
    x0, y0 = extent[0], extent[2] - .04 * (extent[3] - extent[2])
    ax.plot([x0, x0 + bar], [y0, y0], color=INK, lw=3, solid_capstyle="butt")
    ax.text(x0 + bar / 2, y0, f"{bar:g} km\n", ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_axis_off()
    scale_bar(fig, hexes, ax, "Trips per cell")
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
