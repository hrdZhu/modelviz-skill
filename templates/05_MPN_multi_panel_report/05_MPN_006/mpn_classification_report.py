"""分类模型综合报告图

在一页内展示 ROC、PR、混淆矩阵与分数分布。

数据列（data/data.csv，示例为模拟数据）：label, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(6)
    y = rng.binomial(1, .32, 600)
    return pd.DataFrame({"label": y, "score": 1 / (1 + np.exp(-(rng.normal(0, 1, 600) + 2.1 * y - 1.3)))}).round(4)


def draw(data):
    y, s = data["label"].to_numpy(), data["score"].to_numpy()
    fpr, tpr, cut = roc_curve(y, s)
    k = (tpr - fpr).argmax()
    precision, recall, _ = precision_recall_curve(y, s)
    guess = (s >= cut[k]).astype(int)
    table = confusion_matrix(y, guess)
    fig, axes = canvas(f"The classifier reaches AUC = {auc(fpr, tpr):.2f}", f"Threshold {cut[k]:.2f} maximises Youden's J; accuracy at that point {np.mean(guess == y):.0%}", (8, 6.4), nrows=2, ncols=2)
    a, b, c, d = axes.flat
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    a.fill_between(fpr, tpr, color=PALETTE[0], alpha=.12, lw=0)
    a.plot(fpr, tpr, color=PALETTE[0], lw=2.2)
    a.scatter(fpr[k], tpr[k], s=80, color=PALETTE[3], edgecolor="white", zorder=3)
    a.set(xlabel="False positive rate", ylabel="True positive rate")
    panel(a, "a  ROC curve")
    b.axhline(y.mean(), color=MUTED, ls="--", lw=1)
    b.plot(recall, precision, color=PALETTE[2], lw=2.2)
    b.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    panel(b, f"b  Precision-recall, AP = {average_precision_score(y, s):.2f}")
    share = table / table.sum(1, keepdims=True)
    c.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(table):
        c.text(j, i, f"{v}\n{share[i, j]:.0%}", ha="center", va="center", size=11, color=ink_on(SEQ(share[i, j])))
    c.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted 0", "Predicted 1"], yticklabels=["Actual 0", "Actual 1"])
    bare(c)
    panel(c, "c  Confusion matrix")
    bins = np.linspace(0, 1, 26)
    for label, color in ((0, MUTED), (1, PALETTE[1])):
        d.hist(s[y == label], bins, color=color, alpha=.6, label=f"Class {label}", density=True)
    d.axvline(cut[k], color=PALETTE[3], lw=1.4)
    d.set(xlabel="Predicted probability", ylabel="Density")
    d.legend()
    panel(d, "d  Score separation")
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
