"""分组相关性热图

用分组矩阵热图展示变量组内和组间的相关性格局。

数据列（data/data.csv，示例为模拟数据）：Leaf:SLA, Leaf:LDMC, Leaf:Leaf N, Leaf:Leaf P, Root:SRL, Root:RTD, Root:Root N, Stem:Density, Stem:Height, Stem:Bark, Soil:Moisture, Soil:SOC, Soil:Total N, Soil:pH
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(9)
    groups = {"Leaf": ["SLA", "LDMC", "Leaf N", "Leaf P"], "Root": ["SRL", "RTD", "Root N"], "Stem": ["Density", "Height", "Bark"], "Soil": ["Moisture", "SOC", "Total N", "pH"]}
    f = rng.normal(size=(85, 4))
    return pd.DataFrame({f"{g}:{n}": s * .9 * f[:, k] + .45 * f[:, (k + 1) % 4] + rng.normal(0, .65, 85) for k, (g, names) in enumerate(groups.items()) for n, s in zip(names, (1, -1, 1, 1))}).round(4)


def draw(data):
    group, names = zip(*(c.split(":") for c in data))
    kinds, n = list(dict.fromkeys(group)), len(names)
    place = np.arange(n) + .45 * np.array([kinds.index(g) for g in group])
    R = data.corr().to_numpy()
    fig, (ax, small) = canvas("Traits correlate more strongly within organs than between them", "Left: variable-level Pearson r, split into group blocks; right: mean |r| for each pair of groups", (9.8, 5.7), ncols=2, width_ratios=[2.2, 1])
    for (i, j), r in np.ndenumerate(R):
        shade = DIV((r + 1) / 2) if i != j else HAIR
        ax.add_patch(Rectangle((place[j] - .5, place[i] - .5), 1, 1, fc=shade, ec="white", lw=.8))
        if i != j and abs(r) > .4:
            ax.text(place[j], place[i], f"{r:.1f}", ha="center", va="center", size=7, color=ink_on(shade))
    for k, g in enumerate(kinds):
        own = place[[x == g for x in group]]
        ax.plot([own[0] - .45, own[-1] + .45], [-.85, -.85], color=PALETTE[k], lw=5, solid_capstyle="butt")
        ax.text(own.mean(), -1.2, g, ha="center", va="bottom", weight="bold")
    ax.set(xlim=(-.55, place[-1] + .55), ylim=(place[-1] + .55, -1.9), xticks=place, yticks=place, xticklabels=names, yticklabels=names, aspect="equal")
    ax.tick_params(axis="x", rotation=60, labelcolor=INK)
    ax.tick_params(axis="y", labelcolor=INK)
    bare(ax)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r", shrink=.55)
    A = np.abs(R) + np.diag([np.nan] * n)
    label = np.array(group)
    M = np.array([[np.nanmean(A[np.ix_(label == a, label == b)]) for b in kinds] for a in kinds])
    small.imshow(M, cmap=SEQ, vmin=0, vmax=M.max())
    for (i, j), v in np.ndenumerate(M):
        small.text(j, i, f"{v:.2f}", ha="center", va="center", weight="bold" if i == j else "normal", color=ink_on(SEQ(v / M.max())))
    small.set(xticks=range(len(kinds)), yticks=range(len(kinds)), xticklabels=kinds, yticklabels=kinds)
    small.tick_params(labelcolor=INK)
    bare(small)
    panel(small, "Mean |r| by group")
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
