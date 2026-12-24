"""分面排序条形图

用多个小面板分别排序并高亮同一对象，便于跨指标比较。

数据列（data/data.csv，示例为模拟数据）：metric, item, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(25)
    metrics = ["Accuracy", "Speed", "Memory", "Robustness", "Fairness", "Cost"]
    return pd.DataFrame([[m, f"Model {c}", rng.uniform(35, 95) + 12 * (c == "D")] for m in metrics for c in "ABCDEF"],
                        columns=["metric", "item", "score"]).round(1)


def draw(data):
    focus, metrics = "Model D", data["metric"].unique()
    place = data.assign(rank=data.groupby("metric")["score"].rank(ascending=False)).query("item == @focus")["rank"]
    fig, axes = canvas(f"{focus} ranks in the top two on {(place <= 2).sum()} of {len(metrics)} metrics",
                       "Scores out of 100, sorted within each panel", (8, 5), nrows=2, ncols=3)
    for ax, metric in zip(axes.flat, metrics):
        part = data[data["metric"] == metric].sort_values("score").reset_index(drop=True)
        hot = part["item"] == focus
        ax.barh(part.index, part["score"], height=.7, color=np.where(hot, PALETTE[1], "#C9D3DC"))
        for y, (name, v) in enumerate(zip(part["item"], part["score"])):
            ax.text(2, y, name, va="center", size=8, weight="bold" if hot[y] else "normal")
            ax.text(v + 1.5, y, f"{v:.0f}", va="center", size=8, color=MUTED)
        ax.set(xlim=(0, 115), xticks=[], yticks=[])
        bare(ax)
        panel(ax, f"{metric}  #{len(part) - int(np.flatnonzero(hot)[0])}")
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
