"""层次聚类树状图

用树状图展示样本层次聚类过程、合并距离和切割得到的类别。

数据列（data/data.csv，示例为模拟数据）：region, GDP, Edu, Health, Green
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.cluster import hierarchy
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


def demo_data():
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(c, .7, (8, 4)) for c in (0, 2.4, 5)])
    frame = pd.DataFrame(X, columns=["GDP", "Edu", "Health", "Green"]).round(3)
    frame.insert(0, "region", [f"Region {i + 1:02d}" for i in range(24)])
    return frame


def draw(data):
    groups = 3
    tree = hierarchy.linkage(StandardScaler().fit_transform(data.iloc[:, 1:]), "ward")
    cut = (tree[-groups, 2] + tree[-groups + 1, 2]) / 2
    fig, ax = canvas(f"Regions fall into {groups} development tiers",
                     "Ward linkage on standardised indicators; the dashed line marks the cut", (6.4, 5.8))
    hierarchy.set_link_color_palette(PALETTE[:groups])
    hierarchy.dendrogram(tree, labels=data["region"].tolist(), orientation="right", ax=ax,
                         color_threshold=cut, above_threshold_color=MUTED, leaf_font_size=8.5)
    ax.axvline(cut, color=INK, ls=(0, (4, 3)), lw=1)
    ax.text(cut, ax.get_ylim()[1], f" cut = {cut:.1f}", va="bottom", size=8)
    ax.set_xlabel("Ward distance")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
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
