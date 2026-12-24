"""双参数盈亏平衡热图

用二维情景热图与临界线展示两个参数联合变化时的结论翻转。

数据列（data/data.csv，示例为模拟数据）：carbon_price, capital_cost, net_value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import RegularGridInterpolator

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rows = [[p, i, 1e-3 * (p * 1450 - 28 * 1450) * (1 - 1.05 ** -20) / .05 - 1e-3 * i * 1000] for p in np.arange(30, 111, 8) for i in np.arange(300, 1101, 100)]
    return pd.DataFrame(rows, columns=["carbon_price", "capital_cost", "net_value"]).round(2)


def draw(data):
    wide = data.pivot(index="capital_cost", columns="carbon_price", values="net_value")
    x, y, z = wide.columns.to_numpy(float), wide.index.to_numpy(float), wide.to_numpy()
    limit, base = np.abs(z).max(), (70, 700)
    f = RegularGridInterpolator((y, x), z)
    grid = np.linspace(x[0], x[-1], 400)
    row = f(np.c_[np.full(400, base[1]), grid])
    flip = grid[np.abs(row).argmin()]
    fig, ax = canvas(f"The project breaks even at a carbon price of {flip:.0f}", f"capital cost {base[1]}; black line = zero contour, star = base case", (7.6, 5.2))
    dx, dy = np.diff(x)[0], np.diff(y)[0]
    mesh = ax.pcolormesh(x, y, z, cmap=DIV, vmin=-limit, vmax=limit, edgecolor="white", lw=1.4, shading="nearest")
    for (i, j), v in np.ndenumerate(z):
        ax.text(x[j], y[i], f"{v:.0f}", ha="center", va="center", size=8, color=ink_on(DIV(v / limit / 2 + .5)))
    ax.contour(x, y, z, levels=[0], colors=[INK], linewidths=2.6)
    ax.scatter(*base, marker="*", s=330, color=PALETTE[1], edgecolor="white", lw=1.3, zorder=4)
    ax.plot([base[0], flip], [base[1]] * 2, color=PALETTE[1], lw=2, zorder=3)
    ax.set(xlabel="Carbon price", ylabel="Capital cost", xticks=x, yticks=y, xlim=(x[0] - dx / 2, x[-1] + dx / 2), ylim=(y[0] - dy / 2, y[-1] + dy / 2))
    bare(ax)
    scale_bar(fig, mesh, ax, "Net value")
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
