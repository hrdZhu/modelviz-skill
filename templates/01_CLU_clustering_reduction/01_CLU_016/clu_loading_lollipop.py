"""主成分载荷棒棒糖图

用分面棒棒糖图展示每个主成分上各变量载荷的方向与大小。

数据列（data/data.csv，示例为模拟数据）：GDP, Income, Exports, PM2.5, SO2, Sewage, Forest, Parks, Schools
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(16)
    f = rng.normal(size=(150, 3))
    names = ["GDP", "Income", "Exports", "PM2.5", "SO2", "Sewage", "Forest", "Parks", "Schools"]
    X = np.repeat(f, 3, axis=1) + rng.normal(0, .55, (150, 9))
    X[:, 6:8] -= .5 * X[:, 3:5]
    return pd.DataFrame(X, columns=names).round(3)


def draw(data):
    model = PCA(3).fit(StandardScaler().fit_transform(data))
    loading = model.components_.T * np.sqrt(model.explained_variance_)
    order = np.lexsort((-np.abs(loading).max(1), np.abs(loading).argmax(1)))[::-1]
    fig, axes = canvas("What each principal component measures",
                       "Loadings; filled markers exceed 0.5 in absolute value", (8.2, 4.4), ncols=3, sharey=True)
    y = np.arange(len(order))
    for j, ax in enumerate(axes):
        value = loading[order, j]
        color = np.where(value > 0, PALETTE[0], PALETTE[3])
        strong = np.abs(value) > .5
        ax.hlines(y, 0, value, color=color, lw=np.where(strong, 2.4, 1))
        ax.scatter(value, y, s=62, c=np.where(strong, color, "white"), edgecolor=color, zorder=3)
        ax.axvline(0, color=INK, lw=.8)
        ax.set(xlim=(-1.1, 1.1), xlabel="Loading", yticks=y, yticklabels=data.columns[order])
        panel(ax, f"PC{j + 1} · {model.explained_variance_ratio_[j]:.0%}")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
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
