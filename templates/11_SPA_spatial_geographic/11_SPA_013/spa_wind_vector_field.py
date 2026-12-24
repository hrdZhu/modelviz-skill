"""风场矢量图

用流线、箭头和风速底色展示矢量场空间结构。

数据列（data/data.csv，示例为模拟数据）：lon, lat, u, v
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
    gy, gx = np.meshgrid(np.linspace(10, 40, 31), np.linspace(105, 150, 46), indexing="ij")
    dx, dy = (gx - 130) * np.cos(np.radians(gy)), gy - 23
    r = np.hypot(dx, dy) + 1e-6
    v = 32 * (r / 2.4) * np.exp(1 - r / 2.4) ** .55
    u = -v * dy / r - .35 * v * dx / r + 5 * np.tanh((gy - 27) / 4)
    w = v * dx / r - .35 * v * dy / r + 1.4 * np.sin(gx / 6)
    return pd.DataFrame({"lon": gx.ravel(), "lat": gy.ravel(), "u": u.ravel(), "v": w.ravel()}).round(3)


def draw(data):
    grid = data.pivot(index="lat", columns="lon", values=["u", "v"])
    u, v = grid["u"].to_numpy(), grid["v"].to_numpy()
    x, y = grid["u"].columns.to_numpy(float), grid.index.to_numpy(float)
    speed = np.hypot(u, v)
    i, j = np.unravel_index(speed.argmax(), speed.shape)
    curl = np.gradient(v, x, axis=1) / np.cos(np.radians(y))[:, None] - np.gradient(u, y, axis=0)
    a, b = np.unravel_index(curl.argmax(), curl.shape)
    fig, ax = canvas(f"Winds reach {speed.max():.0f} m/s around the cyclone at {y[a]:.0f}°N, {x[b]:.0f}°E", "Colour = wind speed; streamlines show direction; arrows are sampled every third grid point", (8.4, 5.6))
    storm = LinearSegmentedColormap.from_list("storm", ["#1B1446", "#3E2A85", "#8B3591", "#D5506F", "#F89A5B", "#FDE9A9"])
    mesh = ax.contourf(x, y, speed, levels=np.arange(0, speed.max() + 3, 3), cmap=storm)
    ax.streamplot(x, y, u, v, color="white", density=1.5, linewidth=.35 + 1.5 * speed / speed.max(), arrowsize=.01)
    s = slice(1, None, 3)
    arrows = ax.quiver(x[s], y[s], u[s, s], v[s, s], color="#FFD166", scale=260, width=.0026, headwidth=4.5)
    ax.quiverkey(arrows, .9, 1.035, 20, "20 m/s", labelpos="E", coordinates="axes")
    ax.scatter(x[b], y[a], marker="o", s=70, facecolor="none", edgecolor="white", lw=2.4, zorder=4)
    ax.set(xlabel="Longitude, °E", ylabel="Latitude, °N", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
    ax.set_aspect(1 / np.cos(np.radians(y.mean())))
    scale_bar(fig, mesh, ax, "Wind speed, m/s")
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
