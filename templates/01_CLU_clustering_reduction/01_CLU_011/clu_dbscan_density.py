"""DBSCAN 密度聚类图

用核心点、边界点和噪声点展示 DBSCAN 对任意形状簇的识别结果。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle
from sklearn.cluster import DBSCAN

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
    rng = np.random.default_rng(11)
    t = rng.uniform(0, np.pi, 150)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), .45 - np.sin(t)]
    X = np.vstack([a, b, rng.uniform((-1.4, -1), (2.4, 1.5), (30, 2))])
    X[:300] += rng.normal(0, .07, (300, 2))
    return pd.DataFrame(X, columns=["x", "y"]).round(3)


def draw(data):
    eps, need, X = .17, 6, data.to_numpy(float)
    model = DBSCAN(eps=eps, min_samples=need).fit(X)
    core = np.zeros(len(X), bool)
    core[model.core_sample_indices_] = True
    label = model.labels_
    fig, ax = canvas("Density clustering follows curved shapes",
                     f"DBSCAN, eps = {eps}, min samples = {need}; {np.sum(label < 0)} points flagged as noise", (7, 4.6))
    for c in range(label.max() + 1):
        color, here = PALETTE[c % 8], label == c
        for centre in X[here & core]:
            ax.add_patch(Circle(centre, eps, color=color, alpha=.045, lw=0))
        ax.scatter(*X[here & core].T, s=22, color=color, label=f"Cluster {c + 1}: core")
        ax.scatter(*X[here & ~core].T, s=26, facecolor="white", edgecolor=color, label=f"Cluster {c + 1}: border")
    ax.scatter(*X[label < 0].T, marker="x", s=26, color=MUTED, lw=1.1, label="Noise")
    ax.set(aspect="equal", xlabel="x", ylabel="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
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
