"""Spearman层次聚类相关性热图

用 Spearman 相关系数、显著性和层次聚类展示两组变量的关联模式。

数据列（data/data.csv，示例为模拟数据）：env_Temp, env_Rain, env_Wind, env_Light, env_pH, env_Salt, env_DO, env_EC, sp_01, sp_02, sp_03, sp_04, sp_05, sp_06, sp_07, sp_08, sp_09, sp_10, sp_11, sp_12, sp_13, sp_14
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.cluster import hierarchy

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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(2)
    driver = rng.normal(size=(60, 4))
    frame = {f"env_{n}": driver[:, i % 4] + rng.normal(0, .6, 60)
             for i, n in enumerate(["Temp", "Rain", "Wind", "Light", "pH", "Salt", "DO", "EC"])}
    frame |= {f"sp_{i + 1:02d}": driver[:, i % 4] * (-1) ** i + rng.normal(0, .9, 60)
              for i in range(14)}
    return pd.DataFrame(frame).round(3)


def draw(data):
    env = [c for c in data if c.startswith("env_")]
    species = [c for c in data if c.startswith("sp_")]
    test = [[stats.spearmanr(data[a], data[b]) for b in env] for a in species]
    rho = np.array([[t.statistic for t in line] for line in test])
    p = np.array([[t.pvalue for t in line] for line in test])
    fig, ax = canvas("Species respond to four environmental gradients",
                     "Spearman rank correlation, average-linkage order; * p<0.05  ** p<0.01  *** p<0.001",
                     (6.8, 6.4), mosaic=".t;lh", width_ratios=[1, 5], height_ratios=[1, 7])
    row_tree = hierarchy.linkage(rho, "average")
    col_tree = hierarchy.linkage(rho.T, "average")
    style = {"no_labels": True, "color_threshold": 0, "above_threshold_color": MUTED}
    rows = hierarchy.dendrogram(row_tree, ax=ax["l"], orientation="left", **style)["leaves"]
    cols = hierarchy.dendrogram(col_tree, ax=ax["t"], **style)["leaves"]
    ax["l"].invert_yaxis()
    for key in "lt":
        ax[key].axis("off")
    grid, sig = rho[np.ix_(rows, cols)], p[np.ix_(rows, cols)]
    mesh = ax["h"].pcolormesh(grid, cmap=DIV, vmin=-1, vmax=1, edgecolor="white", lw=1.5)
    for (i, j), value in np.ndenumerate(sig):
        ax["h"].text(j + .5, i + .56, stars(value), ha="center", va="center",
                     color=ink_on(DIV((grid[i, j] + 1) / 2)))
    ax["h"].set_xticks(np.arange(len(cols)) + .5, [env[c][4:] for c in cols])
    ax["h"].set_yticks(np.arange(len(rows)) + .5, [species[r] for r in rows])
    ax["h"].yaxis.tick_right()
    ax["h"].invert_yaxis()
    bare(ax["h"])
    scale_bar(fig, mesh, ax["h"], "Spearman rho", location="bottom", shrink=.5)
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
