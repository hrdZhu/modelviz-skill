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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(4)
    x, y = rng.uniform(20, 80, 60), rng.uniform(2, 10, 60)
    z = 90 - .018 * (x - 55) ** 2 - 1.5 * (y - 6.4) ** 2 + .05 * (x - 55) * (y - 6.4) + rng.normal(0, 2, 60)
    return pd.DataFrame({"temperature": x, "ph": y, "yield": z}).round(2)


def draw(data):
    x, y, z = data.to_numpy(float).T
    cx, cy, sx, sy = x.mean(), y.mean(), x.std(), y.std()

    def design(u, v):
        u, v = (u - cx) / sx, (v - cy) / sy
        return np.stack([np.ones_like(u), u, v, u * v, u ** 2, v ** 2], -1)

    beta = np.linalg.lstsq(design(x, y), z, rcond=None)[0]
    fitted = design(x, y) @ beta
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 60), np.linspace(y.min(), y.max(), 60))
    gz = design(gx, gy) @ beta
    top = np.unravel_index(gz.argmax(), gz.shape)
    fig = canvas(f"Yield peaks near {gx[top]:.0f} °C and pH {gy[top]:.1f}", f"Quadratic response surface, R² = {r2_score(z, fitted):.2f}; stems show residuals", (9.4, 5), nrows=1)[0]
    fig.axes[0].remove()
    spec = fig.add_gridspec(2, 2, width_ratios=[1.8, 1])
    ax, flat, check = fig.add_subplot(spec[:, 0], projection="3d"), fig.add_subplot(spec[0, 1]), fig.add_subplot(spec[1, 1])
    ax.plot_surface(gx, gy, gz, cmap=SEQ, alpha=.82, lw=0, rstride=2, cstride=2)
    floor = z.min() - 18
    ax.contourf(gx, gy, gz, zdir="z", offset=floor, cmap=SEQ, levels=9, alpha=.75)
    for a, b, c, f in zip(x, y, z, fitted):
        ax.plot([a, a], [b, b], [c, f], color=INK, lw=.7)
    ax.scatter(x, y, z, s=16, color=PALETTE[1], edgecolor=INK, lw=.4, depthshade=False)
    ax.set(xlabel="Temperature", ylabel="pH", zlabel="Yield", zlim=(floor, z.max() + 2), box_aspect=(1, 1, .85))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = HAIR
    lines = flat.contour(gx, gy, gz, levels=8, cmap=SEQ)
    flat.clabel(lines, fontsize=7)
    flat.scatter(gx[top], gy[top], marker="*", s=150, color=PALETTE[3], zorder=3)
    flat.set(xlabel="Temperature", ylabel="pH")
    panel(flat, "Contours and optimum")
    check.plot([z.min(), z.max()], [z.min(), z.max()], color=INK, lw=1)
    check.scatter(z, fitted, s=16, color=PALETTE[0], alpha=.8, lw=0)
    check.set(xlabel="Observed", ylabel="Fitted")
    panel(check, "Goodness of fit")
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
