"""聚类特征画像热图

用标准化均值热图和样本量条展示每个簇的特征画像。

数据列（data/data.csv，示例为模拟数据）：cluster, Income, Age, Visits, Basket, Discount, Loyalty, Returns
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
    rng = np.random.default_rng(19)
    names = ["Income", "Age", "Visits", "Basket", "Discount", "Loyalty", "Returns"]
    centre = rng.normal(0, 1.3, (5, 7))
    rows = [[f"Segment {k + 1}", *rng.normal(centre[k], .8)] for k, n in enumerate((120, 85, 60, 45, 30)) for _ in range(n)]
    return pd.DataFrame(rows, columns=["cluster", *names]).round(3)


def draw(data):
    feature = data.columns[1:]
    z = data[feature].apply(lambda v: (v - v.mean()) / v.std())
    mean = z.groupby(data["cluster"]).mean()
    size = data["cluster"].value_counts().reindex(mean.index)
    fig, ax = canvas("Each segment has a distinct profile",
                     "Cell = cluster mean in standard deviations from the overall mean", (7.6, 4.2),
                     mosaic="hb", width_ratios=[4.5, 1])
    mesh = ax["h"].pcolormesh(mean, cmap=DIV, vmin=-1.8, vmax=1.8, edgecolor="white", lw=2.5)
    for (i, j), v in np.ndenumerate(mean.to_numpy()):
        ax["h"].text(j + .5, i + .5, f"{v:+.1f}", ha="center", va="center", size=8.5, color=ink_on(DIV((v + 1.8) / 3.6)))
    ax["h"].set_xticks(np.arange(len(feature)) + .5, feature)
    ax["h"].set_yticks(np.arange(len(mean)) + .5, mean.index)
    ax["h"].xaxis.tick_top()
    bare(ax["h"])
    ax["b"].barh(np.arange(len(size)) + .5, size, height=.55, color=PALETTE[0])
    for i, v in enumerate(size):
        ax["b"].text(v + 3, i + .5, f"{v}", va="center", size=8.5)
    ax["b"].set(yticks=[], xticks=[], xlim=(0, size.max() * 1.3), ylim=(0, len(size)))
    ax["b"].set_title("Samples", size=9, color=MUTED, loc="left")
    bare(ax["b"])
    for key in "hb":
        ax[key].invert_yaxis()
    scale_bar(fig, mesh, ax["h"], "z-score", location="bottom", shrink=.4)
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
