"""三维组合分析图

用三维曲面、网格和散点组合展示两个变量与响应值之间的非线性关系。

数据列（data/data.csv，示例为模拟数据）：temperature, ph, yield
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score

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
    rng = np.random.default_rng(4)
    t, p = rng.uniform(20, 90, 260), rng.uniform(2, 11, 260)
    u, v = (t - 55) / 14, (p - 6.5) / 2
    z = 58 + 9 * np.exp(-((u - 1.1) ** 2 + (v - .9) ** 2)) + 7 * np.exp(-((u + 1.3) ** 2 + (v + .8) ** 2) / 1.2) - 8 * np.exp(-((u - .9) ** 2 + (v + 1) ** 2)) - 5 * np.exp(-((u + 1.2) ** 2 + (v - 1.2) ** 2)) + rng.normal(0, .5, 260)
    return pd.DataFrame({"temperature": t, "ph": p, "yield": z}).round(3)


def draw(data):
    x, y, z = data.to_numpy().T
    lo, hi = np.c_[x, y].min(0), np.c_[x, y].max(0)
    scale = lambda a, b: (np.c_[a, b] - lo) / (hi - lo)
    model = GaussianProcessRegressor(RBF(.18, (.05, 1)) + WhiteKernel(.05), normalize_y=True, random_state=0).fit(scale(x, y), z)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 70), np.linspace(lo[1], hi[1], 70))
    f = model.predict(scale(gx.ravel(), gy.ravel())).reshape(gx.shape)
    i, j = np.unravel_index(f.argmax(), f.shape)
    fig = canvas(f"Yield peaks near {gx[i, j]:.0f} °C and pH {gy[i, j]:.1f}", f"Gaussian-process response surface, R² = {r2_score(z, model.predict(scale(x, y))):.2f}; floor and walls = projections; dots = trials", (8, 6.8), mosaic=[["s"]], subplot_kw={"projection": "3d"})[0]
    ax = fig.axes[0]
    fire = LinearSegmentedColormap.from_list("fire", ["#1D2A6B", "#2E7DAF", "#6CC5B0", "#F7E08B", "#F28C4B", "#B7274C"])
    floor, limits = f.min() - .95 * np.ptp(f), (f.min(), f.max())
    ax.contourf(gx, gy, f, 24, zdir="z", offset=floor, cmap=fire)
    ax.contour(gx, gy, f, 10, zdir="z", offset=floor, colors="white", linewidths=.5)
    ax.contour(gx, gy, f, 14, zdir="x", offset=lo[0] - 3, cmap=fire, linewidths=.9)
    ax.contour(gx, gy, f, 14, zdir="y", offset=hi[1] + .4, cmap=fire, linewidths=.9)
    shown = ax.plot_surface(gx, gy, f, cmap=fire, rstride=2, cstride=2, lw=.3, edgecolor="#FFFFFFB0", alpha=.95, vmin=limits[0], vmax=limits[1])
    ax.scatter(x, y, z, s=5, color=INK, alpha=.6, depthshade=False)
    ax.plot([gx[i, j]] * 2, [gy[i, j]] * 2, [floor, f.max()], color=INK, lw=1, ls="--")
    ax.set(xlabel="Temperature, °C", ylabel="pH", zlabel="Yield, %", xlim=(lo[0] - 3, hi[0]), ylim=(lo[1], hi[1] + .4), zlim=(floor, f.max()), box_aspect=(1.15, 1.15, .95))
    ax.view_init(24, -52)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.975, .98, .985, 1))
        axis._axinfo["grid"]["color"] = HAIR
    scale_bar(fig, shown, ax, "Yield, %", shrink=.6)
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
