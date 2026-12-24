"""三维堆叠图

用多层三维堆叠面展示不同平面上的矩阵数值或热力分布。

数据列（data/data.csv，示例为模拟数据）：depth, row, col, value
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(15)
    rows = []
    for k, depth in enumerate((10, 30, 60, 100, 150)):
        base = ndimage.gaussian_filter(rng.normal(size=(36, 36)), 4.2)
        base = (base - base.mean()) / base.std() * 4.5 + 32 - 4 * k + 5 * np.sin(np.arange(36) / 6 + k)[:, None]
        rows += [[depth, r, c, base[r, c]] for r in range(36) for c in range(36)]
    return pd.DataFrame(rows, columns=["depth", "row", "col", "value"]).round(2)


def draw(data):
    depths = np.sort(data["depth"].unique())
    norm = Normalize(*np.quantile(data["value"], [.01, .99]))
    moist = LinearSegmentedColormap.from_list("moist", ["#7B2D26", "#D9713C", "#F6D98B", "#8CCFB3", "#2A86A8", "#25306F"])
    mean = data.groupby("depth")["value"].mean()
    fig, ax = canvas(f"Moisture falls from {mean.iloc[0]:.0f}% to {mean.iloc[-1]:.0f}% with depth", "One field layer per sampling depth with contour lines; dashed columns = three boreholes", (7.6, 7), subplot_kw={"projection": "3d"})
    top = len(depths) - 1
    for level, depth in enumerate(depths[::-1]):
        grid = data[data["depth"] == depth].pivot(index="row", columns="col", values="value").to_numpy()
        n, m = grid.shape
        ax.contourf(np.arange(m), np.arange(n), grid, np.linspace(norm.vmin, norm.vmax, 22), zdir="z", offset=level, cmap=moist, norm=norm, extend="both", zorder=level)
        ax.contour(np.arange(m), np.arange(n), grid, 7, zdir="z", offset=level, colors="white", linewidths=.55, zorder=level + .1)
        ax.plot([0, m - 1, m - 1, 0, 0], [0, 0, n - 1, n - 1, 0], level, color=INK, lw=.9)
        ax.text(m + .5, n + 1, level, f"{depth} cm\n{grid.mean():.0f} ± {grid.std():.0f}%", size=8.5)
    for x, y in ((8, 9), (25, 14), (16, 28)):
        ax.plot([x, x], [y, y], [0, top + .35], color=INK, lw=1, ls="--", zorder=50)
        ax.scatter(x, y, top + .35, color=PALETTE[3], s=22, depthshade=False, zorder=51)
    ax.set(xlabel="Easting, m", ylabel="Northing, m", zticks=[], zlim=(0, top + .4), box_aspect=(1, 1, 1.2))
    ax.view_init(24, -55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.975, .98, .985, 1))
        axis._axinfo["grid"]["color"] = HAIR
    scale_bar(fig, plt.cm.ScalarMappable(norm, moist), ax, "Moisture, %", shrink=.55, location="left")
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
