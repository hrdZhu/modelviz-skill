"""OD 流向地图

用弧线宽度和方向展示起讫点之间的流量。

数据列（data/data.csv，示例为模拟数据）：origin, destination, x0, y0, x1, y1, flow
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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
    rng = np.random.default_rng(12)
    names = ["Harbor", "Capital", "Northgate", "Lakeside", "Westfield", "Southport", "Hilltop", "Eastbay", "Midtown"]
    P = np.array([[9, 2], [5.4, 5], [5.8, 8.6], [2.2, 7], [.8, 3.8], [4.4, .8], [8.6, 7.6], [11, 5.2], [7.3, 4.6]])
    mass = np.array([7, 12, 3, 3, 2.5, 5, 2, 6, 5])
    rows = [[names[i], names[j], *P[i], *P[j], mass[i] * mass[j] ** 1.25 / np.hypot(*(P[i] - P[j])) * rng.uniform(.5, 1.5)] for i in range(9) for j in range(9) if i != j]
    return pd.DataFrame(rows, columns=["origin", "destination", "x0", "y0", "x1", "y1", "flow"]).round(2)


def draw(data):
    keep = data.nlargest(26, "flow").sort_values("flow")
    spots = data.drop_duplicates("origin").set_index("origin")[["x0", "y0"]]
    net = data.groupby("destination")["flow"].sum() - data.groupby("origin")["flow"].sum()
    volume = data.groupby("destination")["flow"].sum() + data.groupby("origin")["flow"].sum()
    fig, ax = canvas(f"{net.idxmax()} gains the most travellers, {net.idxmin()} loses the most", f"Curves bend to the right of travel, light at origin and dark at destination; {len(keep)} largest flows ({keep['flow'].sum() / data['flow'].sum():.0%} of total)", (8.6, 5.9))
    t = np.linspace(0, 1, 41)[:, None]
    for _, r in keep.iterrows():
        a, b = r[["x0", "y0"]].to_numpy(float), r[["x1", "y1"]].to_numpy(float)
        bend = (a + b) / 2 + .2 * np.array([(b - a)[1], -(b - a)[0]])
        path = (1 - t) ** 2 * a + 2 * t * (1 - t) * bend + t ** 2 * b
        width = .6 + 8 * r["flow"] / keep["flow"].max()
        ax.add_collection(LineCollection(np.stack([path[:-1], path[1:]], 1), array=np.linspace(.12, 1, 40), cmap=SEQ, norm=Normalize(0, 1), lw=np.linspace(.35, 1, 40) * width, alpha=.85, zorder=1 + r["flow"] / keep["flow"].max()))
    limit = net.abs().max()
    ax.scatter(spots["x0"], spots["y0"], s=80 + 620 * volume[spots.index] / volume.max(), c=net[spots.index], cmap=DIV, vmin=-limit, vmax=limit, edgecolor="white", lw=2, zorder=5)
    for name, (x, y) in spots.iterrows():
        ax.annotate(f"{name} {net[name]:+.0f}", (x, y), (0, 9 + 13 * np.sqrt(volume[name] / volume.max())), textcoords="offset points", ha="center", va="bottom", weight="bold", size=8.8, zorder=6, bbox={"fc": "white", "ec": "none", "alpha": .75, "pad": .8})
    ax.margins(.09)
    ax.set_aspect("equal")
    ax.set_axis_off()
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-limit, limit), DIV), ax, "Net inflow", shrink=.5)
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
