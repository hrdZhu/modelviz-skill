"""灰色关联度评价图

用关联系数热图与关联度排序展示灰色关联分析结果。

数据列（data/data.csv，示例为模拟数据）：year, reference, Investment, Population, Exports, Education, Rainfall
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


def demo_data():
    rng = np.random.default_rng(6)
    t = np.arange(12)
    ref = 100 + 8 * t + rng.normal(0, 2, 12)
    frame = {"year": 2013 + t, "reference": ref}
    for name, noise, slope in (("Investment", 4, 7.5), ("Population", 6, 3), ("Exports", 15, 8), ("Education", 5, 6), ("Rainfall", 16, 0)):
        frame[name] = 100 + slope * t + rng.normal(0, noise, 12)
    return pd.DataFrame(frame).round(2)


def draw(data):
    series = data.drop(columns="year")
    series = series / series.mean()
    gap = series.drop(columns="reference").sub(series["reference"], axis=0).abs()
    small, large = gap.to_numpy().min(), gap.to_numpy().max()
    xi = (small + .5 * large) / (gap + .5 * large)
    grade = xi.mean().sort_values(ascending=False)
    fig, ax = canvas(f"{grade.index[0]} tracks the reference series best", "Grey relational coefficient by year (ρ = 0.5) and overall grade", (8, 4.3),
                     mosaic="hb", width_ratios=[3, 1])
    mesh = ax["h"].pcolormesh(xi[grade.index].T, cmap=SEQ, edgecolor="white", lw=2)
    ax["h"].set_xticks(np.arange(len(data)) + .5, data["year"], size=8)
    ax["h"].set_yticks(np.arange(len(grade)) + .5, grade.index)
    bare(ax["h"])
    ax["h"].tick_params(axis="y", labelcolor=INK)
    scale_bar(fig, mesh, ax["h"], "Relational coefficient", location="bottom", shrink=.45)
    ax["b"].barh(np.arange(len(grade)) + .5, grade, height=.5, color=PALETTE[0])
    for i, v in enumerate(grade):
        ax["b"].text(v + .02, i + .5, f"{v:.3f}", va="center", weight="bold")
    ax["b"].set(ylim=(0, len(grade)), yticks=[], xticks=[], xlim=(0, 1.25))
    ax["b"].set_title("Grade", size=9.5, weight="bold", loc="left")
    bare(ax["b"])
    ax["h"].invert_yaxis()
    ax["b"].invert_yaxis()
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
