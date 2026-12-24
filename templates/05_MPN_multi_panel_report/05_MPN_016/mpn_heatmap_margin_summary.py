"""热图边缘汇总组合图

在热图上方和右侧添加汇总条形，兼顾细节与总量。

数据列（data/data.csv，示例为模拟数据）：day, hour, trips
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(16)
    hour = np.arange(24)
    rows = []
    for d, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        work = d < 5
        load = 20 + work * (70 * np.exp(-((hour - 8) / 1.6) ** 2) + 80 * np.exp(-((hour - 18) / 2) ** 2)) + (not work) * 45 * np.exp(-((hour - 14) / 4) ** 2)
        rows += [[name, h, v] for h, v in zip(hour, rng.poisson(load))]
    return pd.DataFrame(rows, columns=["day", "hour", "trips"])


def draw(data):
    grid = data.pivot(index="day", columns="hour", values="trips").loc[data["day"].unique()]
    n, m = grid.shape
    by_hour, by_day = grid.sum(), grid.sum(axis=1)
    fig, ax = canvas(f"Trips peak at {by_hour.idxmax()}:00, busiest on {by_day.idxmax()}", "Shared-bike trips per hour with hourly and daily totals", (8.4, 4.6), mosaic="t.;hr", height_ratios=[1, 2.6], width_ratios=[5, 1])
    mesh = ax["h"].pcolormesh(np.arange(m + 1), np.arange(n + 1), grid, cmap=SEQ, edgecolor="white", lw=1.2)
    ax["h"].set_yticks(np.arange(n) + .5, grid.index)
    ax["h"].set_xticks(np.arange(0, m, 3) + .5, [f"{h}:00" for h in grid.columns[::3]])
    ax["h"].invert_yaxis()
    bare(ax["h"])
    ax["t"].bar(np.arange(m) + .5, by_hour, width=.82, color=np.where(by_hour == by_hour.max(), PALETTE[1], "#B7C9D8"))
    ax["t"].set(xlim=(0, m), xticks=[], yticks=[])
    ax["t"].text(int(by_hour.to_numpy().argmax()) + .5, by_hour.max(), by_hour.max(), ha="center", va="bottom", weight="bold", size=8.5)
    ax["r"].barh(np.arange(n) + .5, by_day, height=.74, color=np.where(by_day == by_day.max(), PALETTE[1], "#B7C9D8"))
    for i, v in enumerate(by_day):
        ax["r"].text(v, i + .5, f" {v}", va="center", size=8)
    ax["r"].set(ylim=(n, 0), xticks=[], yticks=[], xlim=(0, by_day.max() * 1.35))
    bare(ax["t"])
    bare(ax["r"])
    scale_bar(fig, mesh, ax["h"], "Trips per hour", location="bottom", shrink=.4)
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
