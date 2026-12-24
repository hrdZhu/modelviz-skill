"""图双变量对角线分割组合三角热图

用对角线分割三角热图在同一单元中展示双变量关系的两类编码。

数据列（data/data.csv，示例为模拟数据）：N Europe, S Europe, W Asia, C Asia, S Asia, E Asia, SE Asia, N Africa, W Africa, E Africa, S Africa, Australia, W USA, E USA, Amazon, La Plata, season
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon, Rectangle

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(5)
    names = ["N Europe", "S Europe", "W Asia", "C Asia", "S Asia", "E Asia", "SE Asia", "N Africa", "W Africa", "E Africa", "S Africa", "Australia", "W USA", "E USA", "Amazon", "La Plata"]
    out = []
    for k, season in enumerate(("Dry", "Wet")):
        f, load = rng.normal(size=(70, 4)), rng.normal(0, .9, (16, 4)) + .35 * k
        out.append(pd.DataFrame(f @ load.T + rng.normal(0, .8, (70, 16)), columns=names).assign(season=season))
    return pd.concat(out).round(3)


def draw(data):
    first, second = data["season"].unique()
    parts = [data[data["season"] == s].drop(columns="season") for s in (first, second)]
    names, n = parts[0].columns, parts[0].shape[1]
    corr = [p.corr().to_numpy() for p in parts]
    gap = np.abs(np.arctanh(corr[0] - np.eye(n) * .5) - np.arctanh(corr[1] - np.eye(n) * .5)) / np.sqrt(sum(1 / (len(p) - 3) for p in parts))
    strong = np.argwhere(np.tril(gap, -1) > 2.58)
    a, b = np.unravel_index(np.tril(gap, -1).argmax(), gap.shape)
    dusk = LinearSegmentedColormap.from_list("dusk", ["#17375E", "#3C7FB1", "#A9D5DE", "#FAF3EA", "#F5B895", "#D9587A", "#6B1E5B"])
    fig, ax = canvas(f"{names[a]} and {names[b]} change most between seasons", f"Upper-left triangle = {first.lower()} season, lower-right = {second.lower()} season; outline = significant difference (Fisher z)", (8.4, 7.2))
    for i in range(n):
        for j in range(i + 1):
            for k, tri in enumerate(([(j, i), (j + 1, i), (j, i + 1)], [(j + 1, i + 1), (j + 1, i), (j, i + 1)])):
                ax.add_patch(Polygon(tri, fc=dusk((corr[k][i, j] + 1) / 2), ec="white", lw=.5))
        ax.text(i + 1.12, i + .5, names[i], va="center", size=8.5)
    for i, j in strong:
        ax.add_patch(Rectangle((j, i), 1, 1, fill=False, ec=INK, lw=1.3, zorder=3))
    ax.set(xlim=(0, n + 1.5), ylim=(n, 0))
    ax.set_xticks(np.arange(n) + .5, names, rotation=45, ha="right", rotation_mode="anchor", size=8.5)
    ax.set_yticks(np.arange(n) + .5, names, size=8.5)
    bare(ax)
    inset = ax.inset_axes([.62, .62, .36, .34])
    low = np.tril_indices(n, -1)
    for k, s in enumerate((first, second)):
        inset.hist(corr[k][low], np.linspace(-1, 1, 21), color=["#3C7FB1", "#D9587A"][k], alpha=.6, label=s)
    inset.set(xlabel="r, all pairs", yticks=[])
    inset.tick_params(labelsize=7.5)
    inset.legend(loc="upper left", fontsize=7.5, handlelength=1)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), dusk), ax, "Pearson r", shrink=.8)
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
