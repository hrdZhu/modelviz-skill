"""地形等高线与剖面图

用晕渲地形、等高线与剖面线展示高程及坡度变化。

数据列（data/data.csv，示例为模拟数据）：c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16, c17, c18, c19, c20, c21, c22, c23, c24, c25, c26, c27, c28, c29, c30, c31, c32, c33, c34, c35, c36, c37, c38, c39, c40, c41, c42, c43, c44, c45, c46, c47, c48, c49, c50, c51,  …
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def demo_data():
    rng = np.random.default_rng(11)
    gy, gx = np.mgrid[0:70, 0:100]
    z = 420 + 900 * np.exp(-((gx - 32) / 17) ** 2 - ((gy - 40) / 14) ** 2) + 650 * np.exp(-((gx - 75) / 14) ** 2 - ((gy - 24) / 17) ** 2) + 900 * ndimage.gaussian_filter(rng.normal(size=(70, 100)), 4) + 160 * ndimage.gaussian_filter(rng.normal(size=(70, 100)), 1.6)
    return pd.DataFrame(z.round(1), columns=[f"c{i}" for i in range(100)])


def draw(data):
    z, cell, route = data.to_numpy(), 90.0, np.array([[8, 12], [32, 40], [55, 32], [75, 24], [94, 60]])  # route = (col, row)
    dy, dx = np.gradient(z, cell)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    light = np.array([-1, 1, 1.3]) / np.linalg.norm([-1, 1, 1.3])
    shade = np.clip((np.dstack([-dx, -dy, np.ones_like(z)]) / np.sqrt(1 + dx ** 2 + dy ** 2)[..., None]) @ light, 0, 1)
    tint = LinearSegmentedColormap.from_list("land", ["#4E9A78", "#A6C979", "#F1DC94", "#D08A4E", "#9A5A44", "#FBF7F2"])
    colour = tint(Normalize(z.min(), z.max())(z))[..., :3] * (.45 + .65 * shade[..., None])
    leg = np.hypot(*np.diff(route, axis=0).T)
    at = np.linspace(0, leg.sum(), 300)
    line = np.c_[[np.interp(at, np.r_[0, leg.cumsum()], route[:, k]) for k in (0, 1)]]
    profile = ndimage.map_coordinates(z, line[::-1], order=1)
    climb = np.diff(profile).clip(0).sum()
    fig, (ax, low) = canvas(f"The route climbs {climb:.0f} m over {at[-1] * cell / 1000:.1f} km", "Hill-shaded relief with contours every 100 m (upper) and the elevation profile along the route (lower)", (8, 7), nrows=2, height_ratios=[2.7, 1])
    ax.imshow(np.clip(colour, 0, 1), origin="lower", interpolation="bilinear")
    levels = np.arange(np.ceil(z.min() / 100) * 100, z.max(), 100)
    lines = ax.contour(z, levels=levels, colors="#6B5B45", linewidths=[1.1 if v % 500 == 0 else .45 for v in levels])
    ax.clabel(lines, levels[::3], fontsize=7, fmt="%.0f")
    ax.plot(*line, color="white", lw=4.5)
    ax.plot(*line, color=PALETTE[3], lw=2.4)
    mark = np.r_[0, leg.cumsum()]
    for k, (c, r) in enumerate(route):
        ax.scatter(c, r, s=130, color=PALETTE[3], edgecolor="white", lw=1.4, zorder=4)
        ax.text(c, r, "ABCDEFGH"[k], ha="center", va="center", color="white", weight="bold", size=8, zorder=5)
        low.axvline(mark[k] * cell / 1000, color=HAIR, lw=1.2)
        low.text(mark[k] * cell / 1000, profile.max() * 1.06, "ABCDEFGH"[k], ha="center", weight="bold", color=PALETTE[3])
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    km = at * cell / 1000
    low.fill_between(km, profile, profile.min() - 60, color="#D9C7A6", lw=0)
    low.plot(km, profile, color="#6B5B45", lw=1.8)
    low.set(xlabel=f"Distance along route, km (mean terrain slope {slope.mean():.0f}°)", ylabel="Elevation, m", xlim=(0, km[-1]), ylim=(profile.min() - 60, profile.max() * 1.16))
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
