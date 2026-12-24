"""密度热带图

用一维颜色带的深浅表示密度，紧凑比较大量分组。

数据列（data/data.csv，示例为模拟数据）：station, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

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
    rng = np.random.default_rng(17)
    rows = [[f"Station {i + 1:02d}", v] for i in range(14) for v in rng.gamma(rng.uniform(3, 9), rng.uniform(2, 5), 150)]
    return pd.DataFrame(rows, columns=["station", "value"]).round(2)


def draw(data):
    med = data.groupby("station")["value"].median().sort_values()
    grid = np.linspace(0, data["value"].quantile(.995), 300)
    fig, ax = canvas("Pollution spreads out as the median rises", "Ink density = probability density; ticks = quartiles, dot = median", (7, 5.2))
    cmap = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", PALETTE[0]])
    for y, name in enumerate(med.index):
        value = data.loc[data["station"] == name, "value"]
        d = stats.gaussian_kde(value)(grid)
        ax.imshow((d / d.max())[None], extent=(grid[0], grid[-1], y - .36, y + .36), cmap=cmap, aspect="auto")
        ax.vlines(value.quantile([.25, .75]), y - .36, y + .36, color=INK, lw=1)
        ax.scatter(med[name], y, s=26, color=PALETTE[1], edgecolor="white", lw=.8, zorder=3)
    ax.set(yticks=range(len(med)), yticklabels=med.index, ylim=(-.6, len(med) - .4), xlabel="NO₂, µg/m³", xlim=(grid[0], grid[-1]))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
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
