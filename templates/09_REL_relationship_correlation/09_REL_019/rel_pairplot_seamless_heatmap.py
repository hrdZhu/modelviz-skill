"""散点图矩阵与无缝相关性热图

用散点矩阵与无缝相关性热图组合展示多变量关系和相关强度。

数据列（data/data.csv，示例为模拟数据）：Strength, Density, Porosity, Curing, Slag, Water
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(19)
    f = rng.normal(size=(150, 2))
    names = ["Strength", "Density", "Porosity", "Curing", "Slag", "Water"]
    X = f @ np.array([[1, .9, -.9, .5, .2, -.6], [.1, 0, .3, .8, .9, -.4]]) + rng.normal(0, .5, (150, 6))
    return pd.DataFrame(X, columns=names).round(4)


def draw(data):
    names, n = data.columns, data.shape[1]
    lead = data.corr()[names[0]].iloc[1:].abs().idxmax()
    fig, axes = canvas(f"{lead} is most closely tied to {names[0].lower()}", "Lower: scatter with local trend; upper: seamless correlation tiles; diagonal: distribution", (7.4, 7), nrows=n, ncols=n, gridspec_kw={"wspace": 0, "hspace": 0})
    fig.get_layout_engine().set(w_pad=0, h_pad=0, wspace=0, hspace=0)
    for i in range(n):
        for j in range(n):
            ax, x, y = axes[i, j], data[names[j]], data[names[i]]
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set(visible=True, color=HAIR)
            if i > j:
                ax.scatter(x, y, s=7, color=PALETTE[0], alpha=.45, lw=0)
                grid = np.linspace(*np.quantile(x, [.02, .98]), 40)
                ax.plot(grid, smooth(x, y, grid, x.std() / 2), color=PALETTE[1], lw=1.7)
                ax.margins(.1)
            elif i < j:
                r, p = stats.pearsonr(x, y)
                shade = DIV((r + 1) / 2)
                ax.set_facecolor(shade)
                ax.spines[:].set_visible(False)
                ax.text(.5, .5, f"{r:.2f}\n{stars(p)}".strip(), transform=ax.transAxes, ha="center", va="center", color=ink_on(shade), size=10)
            else:
                grid = np.linspace(x.min(), x.max(), 100)
                d = stats.gaussian_kde(x)(grid)
                ax.fill_between(grid, d, color="#D5DEE6", lw=0)
                ax.set_ylim(0, d.max() * 1.7)
                ax.text(.5, .9, names[i], transform=ax.transAxes, ha="center", va="top", weight="bold")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), axes, "Pearson r", shrink=.5)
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
