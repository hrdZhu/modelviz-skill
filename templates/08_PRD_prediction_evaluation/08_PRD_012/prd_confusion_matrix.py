"""多分类混淆矩阵图

用行归一化混淆矩阵和各类精确率、召回率评价多分类模型。

数据列（data/data.csv，示例为模拟数据）：actual, predicted
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(12)
    names = ["Water", "Forest", "Crop", "Grass", "Urban", "Bare"]
    P = np.eye(6) * .84 + .16 / 6
    P[3, 2] += .16
    P[2, 3] += .1
    P[5, 4] += .12
    P /= P.sum(1, keepdims=True)
    truth = rng.choice(6, 900, p=[.12, .26, .25, .15, .14, .08])
    return pd.DataFrame({"actual": [names[t] for t in truth], "predicted": [names[rng.choice(6, p=P[t])] for t in truth]})


def draw(data):
    names = data["actual"].value_counts().index.tolist()
    M = confusion_matrix(data["actual"], data["predicted"], labels=names)
    share, n = M / M.sum(1, keepdims=True), len(names)
    off = share - np.eye(n)
    i, j = np.unravel_index(off.argmax(), off.shape)
    expected = (M.sum(0) * M.sum(1)).sum() / M.sum() ** 2
    acc = np.trace(M) / M.sum()
    fig, ax = canvas(f"{names[i]} is most often mistaken for {names[j].lower()}", f"Overall accuracy {acc:.1%}, Cohen's κ = {(acc - expected) / (1 - expected):.2f}; cells show count and row share", (6.8, 5.9))
    hit, miss = LinearSegmentedColormap.from_list("g", ["#E8F3F1", PALETTE[2]]), LinearSegmentedColormap.from_list("r", ["#FFFFFF", PALETTE[3]])
    for (a, b), v in np.ndenumerate(M):
        shade = hit(share[a, b]) if a == b else miss(min(share[a, b] * 3, 1))
        ax.add_patch(Rectangle((b - .5, a - .5), 1, 1, fc=shade, ec="white", lw=2.5))
        if v:
            ax.text(b, a, f"{v}\n{share[a, b]:.0%}", ha="center", va="center", size=9, color=ink_on(shade), weight="bold" if a == b else "normal")
    for k in range(n):
        ax.text(n - .4, k, f"{share[k, k]:.0%}", va="center", weight="bold")
        ax.text(k, n - .3, f"{M[k, k] / max(M[:, k].sum(), 1):.0%}", ha="center", va="center", weight="bold")
    ax.text(n - .4, -.75, "Recall", color=MUTED)
    ax.text(-.6, n - .3, "Precision", ha="right", va="center", color=MUTED)
    ax.set(xlim=(-.5, n + .1), ylim=(n - .05, -.5), xticks=range(n), yticks=range(n), xticklabels=names, yticklabels=names, ylabel="Actual class")
    ax.xaxis.tick_top()
    ax.set_xlabel("Predicted class")
    ax.xaxis.set_label_position("top")
    bare(ax)
    ax.tick_params(labelcolor=INK)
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
