"""NMF 部件分解图

用非负矩阵分解的基矩阵与系数矩阵展示潜在成分及其样本权重。

数据列（data/data.csv，示例为模拟数据）：Al, Si, NO3, SO4, NH4, Zn, Pb, Cu
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import NMF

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


def demo_data():
    rng = np.random.default_rng(22)
    basis = np.array([[8, 6, 1, 0, 0, 1, 0, 2], [0, 1, 7, 8, 2, 0, 1, 0], [1, 0, 0, 1, 1, 7, 9, 5]], float)
    weight = rng.dirichlet((.5, .5, .5), 26) * rng.uniform(.6, 1.5, (26, 1))
    return pd.DataFrame(rng.poisson(weight @ basis * 12) / 12,
                        columns=["Al", "Si", "NO3", "SO4", "NH4", "Zn", "Pb", "Cu"]).round(3)


def draw(data):
    model = NMF(3, init="nndsvda", max_iter=3000, random_state=0)
    W = model.fit_transform(data)
    size = model.components_.sum(1)
    basis, share = model.components_ / size[:, None], W * size
    share /= share.sum(1, keepdims=True)
    order = np.lexsort((-share.max(1), share.argmax(1)))
    fig, (top, low) = canvas("Three latent sources explain the measured mixture",
                             "Non-negative matrix factorisation; source profiles and sample contributions", (7.4, 5.4),
                             nrows=2, height_ratios=[1, 1.25])
    mesh = top.pcolormesh(basis, cmap=SEQ, edgecolor="white", lw=2)
    top.set_xticks(np.arange(data.shape[1]) + .5, data.columns)
    top.set_yticks(np.arange(3) + .5, [f"Source {k + 1}" for k in range(3)])
    top.invert_yaxis()
    bare(top)
    panel(top, "Source profile")
    scale_bar(fig, mesh, top, "Share", shrink=1, aspect=10)
    base = np.zeros(len(order))
    for k in range(3):
        low.bar(range(len(order)), share[order, k], bottom=base, width=.9, color=PALETTE[k], label=f"Source {k + 1}")
        base += share[order, k]
    low.set(xlabel="Samples, grouped by dominant source", ylabel="Contribution", xticks=[], ylim=(0, 1), xlim=(-.6, len(order) - .4))
    panel(low, "Sample contribution")
    low.legend(loc="center left", bbox_to_anchor=(1, .5))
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
