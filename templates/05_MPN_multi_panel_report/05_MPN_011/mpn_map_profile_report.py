"""栅格剖面组合图

组合展示栅格图、行列均值剖面与数值分布。

数据列（data/data.csv，示例为模拟数据）：lon, lat, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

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
    rng = np.random.default_rng(11)
    y, x = np.mgrid[30:42:48j, 100:118:72j]
    z = 24 - 1.1 * (y - 30) + 3 * np.sin((x - 100) / 3) + 25 * ndimage.gaussian_filter(rng.normal(size=x.shape), 4)
    return pd.DataFrame({"lon": x.ravel(), "lat": y.ravel(), "value": z.ravel()}).round(3)


def draw(data):
    grid = data.pivot(index="lat", columns="lon", values="value")
    lon, lat, z = grid.columns.to_numpy(), grid.index.to_numpy(), grid.to_numpy()
    fig, ax = canvas("Temperature falls northward by about one degree per degree latitude", "Raster with zonal and meridional mean ± 1 s.d. and the value histogram", (8.2, 5.8), mosaic="xh;mz", width_ratios=[4, 1.3], height_ratios=[1.1, 4])
    mesh = ax["m"].pcolormesh(lon, lat, z, cmap=DIV.reversed(), shading="nearest", rasterized=True)
    ax["m"].contour(lon, lat, ndimage.gaussian_filter(z, 1.5), levels=6, colors="white", linewidths=.6)
    ax["m"].set(xlabel="Longitude, °E", ylabel="Latitude, °N")
    for key, axis, pos in (("x", 0, lon), ("z", 1, lat)):
        mean, sd = z.mean(axis), z.std(axis)
        if key == "x":
            ax[key].fill_between(pos, mean - sd, mean + sd, color=PALETTE[0], alpha=.18, lw=0)
            ax[key].plot(pos, mean, color=PALETTE[0])
            ax[key].sharex(ax["m"])
            ax[key].tick_params(labelbottom=False)
        else:
            ax[key].fill_betweenx(pos, mean - sd, mean + sd, color=PALETTE[0], alpha=.18, lw=0)
            ax[key].plot(mean, pos, color=PALETTE[0])
            ax[key].sharey(ax["m"])
            ax[key].tick_params(labelleft=False)
    ax["h"].hist(z.ravel(), 24, color=MUTED, alpha=.6)
    ax["h"].set_yticks([])
    scale_bar(fig, mesh, ax["m"], "Temperature, °C", location="bottom", shrink=.5)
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
