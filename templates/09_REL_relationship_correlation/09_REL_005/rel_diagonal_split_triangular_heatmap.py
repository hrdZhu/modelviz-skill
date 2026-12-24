"""图双变量对角线分割组合三角热图

用对角线分割三角热图在同一单元中展示双变量关系的两类编码。

数据列（data/data.csv，示例为模拟数据）：Rain, Temp, VPD, Radiation, Soil water, GPP, ET, Flux, season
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


def demo_data():
    rng = np.random.default_rng(5)
    names, out = ["Rain", "Temp", "VPD", "Radiation", "Soil water", "GPP", "ET", "Flux"], []
    for season, w in (("Dry", .9), ("Wet", .35)):
        f = rng.normal(size=(80, 2))
        load = np.array([[1, 0], [-.6, .8], [-.9, .5], [-.2, 1], [1, -.2], [.5, w], [.4, w], [w, -.6]])
        out.append(pd.DataFrame(f @ load.T + rng.normal(0, .7, (80, 8)), columns=names).assign(season=season))
    return pd.concat(out).round(4)


def draw(data):
    first, second = data["season"].unique()
    parts = [data[data["season"] == s].drop(columns="season") for s in (first, second)]
    names, n = parts[0].columns, parts[0].shape[1]
    shift = np.tril(np.arctanh(parts[1].corr() - np.eye(n) * .5) - np.arctanh(parts[0].corr() - np.eye(n) * .5), -1)
    a, b = np.unravel_index(np.abs(shift).argmax(), shift.shape)
    fig, ax = canvas(f"{names[a]} and {names[b].lower()} change most between seasons", f"Upper-left triangle = {first.lower()} season, lower-right = {second.lower()} season; outline = difference significant (Fisher z)", (7, 6))
    for i in range(1, n):
        for j in range(i):
            z, shades = [], []
            for k, part in enumerate(parts):
                r, p = stats.pearsonr(part.iloc[:, i], part.iloc[:, j])
                shade = DIV((r + 1) / 2)
                ax.add_patch(Polygon([[(j, i), (j + 1, i), (j, i + 1)], [(j + 1, i + 1), (j + 1, i), (j, i + 1)]][k], fc=shade, ec="white", lw=1.2))
                ax.text(j + (.31 if k == 0 else .69), i + (.31 if k == 0 else .72), f"{r:.2f}\n{stars(p)}".strip(), ha="center", va="center", size=7.2, color=ink_on(shade), linespacing=.8)
                z.append(np.arctanh(r))
            if abs(z[0] - z[1]) / np.sqrt(sum(1 / (len(q) - 3) for q in parts)) > 2.58:
                ax.add_patch(Rectangle((j + .03, i + .03), .94, .94, fill=False, ec=INK, lw=1.8, zorder=3))
    for i in range(n):
        ax.text(i + .5, i + .82, names[i], ha="center", va="center", weight="bold", size=9)
    ax.set(xlim=(0, n), ylim=(n + .05, .7), aspect="equal")
    ax.set_axis_off()
    for k, (s, tri) in enumerate(((first, [(6, 1.6), (7, 1.6), (6, 2.6)]), (second, [(7, 2.6), (7, 1.6), (6, 2.6)]))):
        ax.add_patch(Polygon(tri, fc=["#C9D4DD", "#8FA3B4"][k], ec="white"))
        ax.text(6.3 if k == 0 else 6.7, 1.95 if k == 0 else 2.3, s, ha="center", va="center", size=8)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r")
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
