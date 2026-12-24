"""机器学习多维度评估环形图

用多圈环形仪表展示机器学习分类、回归和特征解释的多维度评估结果。

数据列（data/data.csv，示例为模拟数据）：block, metric, model, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(1)
    models = ["Logit", "KNN", "SVM", "Tree", "Forest", "Boosting", "MLP", "Stack"]
    base = np.array([.71, .68, .78, .70, .85, .88, .83, .90])
    rows = [[g, m, n, np.clip(b + rng.normal(0, .035) - .04 * d, 0, 1)] for g, items in {
        "Classification": ["Accuracy", "F1", "AUC"], "Regression": ["R2", "1-RMSE", "1-MAE"], "Shapley share": ["Top 3", "Top 5"]
    }.items() for d, m in enumerate(items) for n, b in zip(models, base)]
    return pd.DataFrame(rows, columns=["block", "metric", "model", "score"]).round(3)


def draw(data):
    wide = data.pivot(index=["block", "metric"], columns="model", values="score").reindex(
        pd.MultiIndex.from_frame(data[["block", "metric"]].drop_duplicates()))
    wide = wide[wide.mean().sort_values(ascending=False).index]
    n = wide.shape[1]
    turn, width = 2 * np.pi * np.arange(n) / (n + 1), 2 * np.pi / (n + 1)
    fig, ax = canvas(f"{wide.columns[0]} ranks first across tasks", "Rings = metrics, spokes = models sorted by mean score; outer bars show the mean",
                     (6.8, 6.9), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N", offset=-28)
    ax.set_theta_direction(-1)
    r, low = 3.0, wide.to_numpy().min() - .05
    maps = [SEQ, LinearSegmentedColormap.from_list("t", ["#EEF6F4", PALETTE[2]]), LinearSegmentedColormap.from_list("o", ["#FCF4E6", PALETTE[1]])]
    for b, (block, part) in enumerate(wide.groupby(level=0, sort=False)):
        for (_, metric), row in part.iterrows():
            shade = maps[b % 3]((row.to_numpy() - low) / (1 - low))
            ax.bar(turn, 1, width=width, bottom=r, color=shade, edgecolor="white", lw=2)
            for a, v, c in zip(turn, row, shade):
                ax.text(a, r + .5, f"{v:.2f}"[1:] if v < 1 else "1", ha="center", va="center", size=7.5, color=ink_on(c))
            ax.text(-width / 2 - .02, r + .5, metric, ha="right", va="center", size=8)
            r += 1
        r += .3
    mean = wide.mean()
    ax.bar(turn, 2.4 * (mean - low) / (1 - low), width=width * .55, bottom=r, color=INK)
    for a, v, name in zip(turn, mean, wide):
        ax.text(a, r + 2.4 * (v - low) / (1 - low) + 1.5, f"{name}\n{v:.2f}", ha="center", va="center", size=8.5, weight="bold")
    ax.text(0, 0, "Models", ha="center", va="center", weight="bold")
    ax.set_ylim(0, r + 4.2)
    ax.axis("off")
    ax.legend(handles=[Patch(color=c, label=k) for c, k in zip([PALETTE[0], PALETTE[2], PALETTE[1]], wide.index.get_level_values(0).unique())],
              loc="lower center", bbox_to_anchor=(.5, -.06), ncols=3)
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
