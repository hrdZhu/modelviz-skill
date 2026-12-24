"""多层编码相关性热图

用多层编码热图同时展示相关系数、显著性和分类属性。

数据列（data/data.csv，示例为模拟数据）：Water:Rain, Water:Humidity, Water:Runoff, Energy:Temp, Energy:Radiation, Energy:PET, Carbon:NDVI, Carbon:LAI, Carbon:GPP, Carbon:Soil C
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle, Wedge
from scipy import stats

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
    rng = np.random.default_rng(3)
    f = rng.normal(size=(90, 3))
    names = ["Rain", "Humidity", "Runoff", "Temp", "Radiation", "PET", "NDVI", "LAI", "GPP", "Soil C"]
    group = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    X = .85 * f[:, group] + .5 * f[:, [1, 1, 2, 2, 0, 2, 0, 0, 1, 0]] + rng.normal(0, .6, (90, 10))
    return pd.DataFrame(X, columns=[f"{['Water', 'Energy', 'Carbon'][g]}:{n}" for g, n in zip(group, names)]).round(4)


def draw(data):
    group, names = zip(*(c.split(":") for c in data))
    n = len(names)
    fig, ax = canvas("Linear and rank correlations agree across the three domains", "Cell colour = Pearson r; ring gauge = |Spearman ρ|; dot = p < 0.01; side strips = variable domain", (7.4, 6.4))
    kinds = list(dict.fromkeys(group))
    for i in range(n):
        for d in (0, 1):
            xy = (-1.05, i - .5) if d else (i - .5, -1.05)
            ax.add_patch(Rectangle(xy, *((.35, .96) if d else (.96, .35)), color=PALETTE[kinds.index(group[i])], lw=0))
        for j in range(n):
            r, p = stats.pearsonr(data.iloc[:, i], data.iloc[:, j])
            rho = stats.spearmanr(data.iloc[:, i], data.iloc[:, j])[0]
            shade = DIV((r + 1) / 2)
            ax.add_patch(FancyBboxPatch((j - .44, i - .44), .88, .88, boxstyle="round,pad=0,rounding_size=.12", fc=shade if i != j else HAIR, ec="none"))
            if i != j:
                ink = ink_on(shade)
                ax.add_patch(Wedge((j, i), .33, 90 - 360 * abs(rho), 90, width=.09, fc=ink, lw=0, alpha=.85))
                if p < .01:
                    ax.scatter(j, i, s=9, color=ink, lw=0)
    ax.set(xlim=(-1.1, n - .4), ylim=(n - .4, -1.1), xticks=range(n), yticks=range(n), xticklabels=names, yticklabels=names, aspect="equal")
    ax.tick_params(axis="x", rotation=40, labelcolor=INK)
    ax.tick_params(axis="y", labelcolor=INK)
    bare(ax)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r")
    fig.legend(handles=[Patch(color=PALETTE[k], label=g) for k, g in enumerate(kinds)], loc="outside lower center", ncols=len(kinds))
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
