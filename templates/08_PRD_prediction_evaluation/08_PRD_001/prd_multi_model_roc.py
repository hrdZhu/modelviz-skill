"""多模型二分类ROC曲线

用多模型 ROC 曲线比较二分类模型的判别能力和 AUC。

数据列（data/data.csv，示例为模拟数据）：label, Logistic, SVM, Forest, Boosting
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import auc, roc_curve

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
    rng = np.random.default_rng(1)
    y = rng.binomial(1, .4, 420)
    frame = {"label": y}
    for name, gap in (("Logistic", 1.1), ("SVM", 1.5), ("Forest", 1.9), ("Boosting", 2.4)):
        frame[name] = 1 / (1 + np.exp(-(rng.normal(size=420) + gap * (y - .5))))
    return pd.DataFrame(frame).round(4)


def draw(data):
    y, models = data["label"].to_numpy(), data.columns[1:]
    rng, grid, result = np.random.default_rng(0), np.linspace(0, 1, 101), {}
    for name in models:
        s, curves, areas = data[name].to_numpy(), [], []
        for _ in range(200):
            i = rng.integers(0, len(y), len(y))
            f, t, _ = roc_curve(y[i], s[i])
            curves.append(np.interp(grid, f, t))
            areas.append(auc(f, t))
        result[name] = roc_curve(y, s)[:2] + (np.quantile(curves, [.025, .975], axis=0), np.quantile(areas, [.025, .975]))
    score = {n: auc(*r[:2]) for n, r in result.items()}
    order = sorted(score, key=score.get)
    fig, (left, right) = canvas(f"{order[-1]} separates the classes best (AUC {score[order[-1]]:.3f})", "ROC curves with the 95% bootstrap band of the leader, and AUC confidence intervals", (8.8, 4.8), ncols=2, width_ratios=[1.3, 1])
    left.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for i, name in enumerate(models):
        f, t, band, _ = result[name]
        if name == order[-1]:
            left.fill_between(grid, *band, color=PALETTE[i], alpha=.16, lw=0)
        left.plot(f, t, color=PALETTE[i], lw=2.6 if name == order[-1] else 1.5)
    left.set(xlabel="False positive rate", ylabel="True positive rate", aspect="equal", xlim=(-.01, 1), ylim=(0, 1.01))
    for k, name in enumerate(order):
        color, (low, high) = PALETTE[list(models).index(name)], result[name][3]
        right.plot([low, high], [k, k], color=color, lw=5, alpha=.35, solid_capstyle="round")
        right.scatter(score[name], k, s=80, color=color, edgecolor="white", zorder=3)
        right.text(low, k + .2, f"{name}  {score[name]:.3f} [{low:.3f}, {high:.3f}]", size=8.5)
    right.set(yticks=[], ylim=(-.5, len(order) - .3), xlabel="AUC")
    right.spines["left"].set_visible(False)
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
