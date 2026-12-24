"""空间移动窗口偏相关栅格

用空间移动窗口偏相关分析计算栅格变量在局部邻域中的相关关系。

数据列（data/data.csv，示例为模拟数据）：row, col, Vegetation, Surface heat, Elevation
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import ndimage, stats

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(2)
    n, m = 60, 80
    noise = lambda s: stats.zscore(ndimage.gaussian_filter(rng.normal(size=(n, m)), s), axis=None)
    gy, gx = np.mgrid[0:n, 0:m]
    height = noise(9)
    veg = .5 * height + noise(2)
    heat = -.8 * height + np.where(gx < m * .5 + 8 * np.sin(gy / 9), -.9, .5) * noise(2) * .1 + np.where(gx < m * .5 + 8 * np.sin(gy / 9), -.9, .6) * (veg - .5 * height) + .5 * noise(1)
    return pd.DataFrame({"row": gy.ravel(), "col": gx.ravel(), "Vegetation": veg.ravel(), "Surface heat": heat.ravel(), "Elevation": height.ravel()}).round(4)


def draw(data):
    window, names = 11, list(data.columns[2:])
    x, y, z = (data.pivot(index="row", columns="col", values=c).to_numpy() for c in names)
    mean = lambda v: ndimage.uniform_filter(v, window, mode="nearest")

    def corr(a, b):
        cov = mean(a * b) - mean(a) * mean(b)
        return cov / np.sqrt((mean(a * a) - mean(a) ** 2) * (mean(b * b) - mean(b) ** 2))

    xy, xz, yz = corr(x, y), corr(x, z), corr(y, z)
    partial = (xy - xz * yz) / np.sqrt((1 - xz ** 2) * (1 - yz ** 2))
    dof = window ** 2 - 3
    cut = np.sqrt(stats.t.ppf(.995, dof) ** 2 / (dof + stats.t.ppf(.995, dof) ** 2))
    kind = np.where(partial < -cut, 0, np.where(partial > cut, 2, 1))
    share = np.bincount(kind.ravel(), minlength=3) / kind.size
    fig, ax = canvas(f"{names[0]} cools {share[0]:.0%} of the area once elevation is controlled", f"Partial correlation of {names[0].lower()} and {names[1].lower()} in an {window} × {window} moving window", (10, 5.6), mosaic="xmm;ymm;zmm", width_ratios=[1, 1.35, 1.35])
    for key, v, name in zip("xyz", (x, y, z), names):
        ax[key].imshow(v, cmap=SEQ, aspect="auto")
        panel(ax[key], name)
    m = ax["m"]
    image = m.imshow(partial, cmap=DIV, vmin=-1, vmax=1)
    m.contour(partial, levels=[-cut, cut], colors=[INK], linewidths=.9)
    m.add_patch(Rectangle((2, 2), window, window, fill=False, ec=PALETTE[1], lw=2.2))
    m.text(window + 3, 2 + window / 2, "window", va="center", weight="bold", bbox={"fc": "white", "ec": "none", "alpha": .75, "pad": 1.5})
    panel(m, f"Partial correlation   negative {share[0]:.0%}   n.s. {share[1]:.0%}   positive {share[2]:.0%}")
    scale_bar(fig, image, m, "Partial r (black line: p = 0.01)")
    for a in ax.values():
        a.set(xticks=[], yticks=[])
        a.spines[:].set_visible(False)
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
