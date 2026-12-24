"""纬向均值剖面图

将栅格地图与纬向、经向均值剖面联合展示空间梯度。

数据列（data/data.csv，示例为模拟数据）：lon, lat, gpp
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
    rng = np.random.default_rng(14)
    lat, lon = np.meshgrid(np.arange(-58, 80, 4), np.arange(-178, 180, 5), indexing="ij")
    land = ndimage.gaussian_filter(rng.normal(size=lat.shape), 3.2) * 9 + .25 * np.cos(np.radians(lat - 25)) > .1
    z = 1.25 * np.exp(-(lat / 13) ** 2) + .75 * np.exp(-((lat - 52) / 11) ** 2) + .45 * np.exp(-((lat + 38) / 8) ** 2) + .15 + ndimage.gaussian_filter(rng.normal(size=lat.shape), 1.5) * 1.1
    return pd.DataFrame({"lon": lon[land], "lat": lat[land], "gpp": z[land].clip(.02)}).round(3)


def draw(data):
    wide = data.pivot(index="lat", columns="lon", values="gpp")
    lat, lon, z = wide.index.to_numpy(float), wide.columns.to_numpy(float), wide.to_numpy()
    by_lat, by_lon = data.groupby("lat")["gpp"], data.groupby("lon")["gpp"]
    peak = by_lat.mean().idxmax()
    fig, ax = canvas(f"Productivity peaks near {abs(peak):.0f}°{'N' if peak >= 0 else 'S'}, with a second belt in the north", "Map of annual productivity with zonal (right) and meridional (top) means; bands = 10th to 90th percentile", (9.4, 5.2), mosaic="t.;mr", width_ratios=[4.6, 1], height_ratios=[1, 3.6])
    m, r, t = ax["m"], ax["r"], ax["t"]
    m.set_facecolor("#F1F4F7")
    mesh = m.pcolormesh(lon, lat, z, cmap=LinearSegmentedColormap.from_list("veg", ["#F3EBD3", "#A9C68A", "#4C8F5B", "#0F4A3C"]), shading="nearest")
    for v in (-23.4, 0, 23.4, 66.6):
        m.axhline(v, color=MUTED, lw=.6, ls="--")
    m.set(xlabel="Longitude", ylabel="Latitude", xticks=range(-120, 121, 60), yticks=range(-30, 61, 30), xlim=(lon[0] - 2.5, lon[-1] + 2.5), ylim=(lat[0] - 2, lat[-1] + 2))
    green = "#2F7A55"
    r.fill_betweenx(by_lat.mean().index, by_lat.quantile(.1), by_lat.quantile(.9), color=green, alpha=.18, lw=0)
    r.plot(by_lat.mean(), by_lat.mean().index, color=green)
    r.set(ylim=m.get_ylim(), yticks=[], xlabel="Zonal mean", xlim=(0, None))
    t.fill_between(by_lon.mean().index, by_lon.quantile(.1), by_lon.quantile(.9), color=green, alpha=.18, lw=0)
    t.plot(by_lon.mean(), color=green)
    t.set(xlim=m.get_xlim(), xticks=[], ylabel="Mean", ylim=(0, None))
    scale_bar(fig, mesh, [m, r], "GPP, kg C m⁻² yr⁻¹")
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
