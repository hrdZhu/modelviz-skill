"""克利夫兰点图

用点位而非条形长度比较多组多序列数值，适合密集类别。

数据列（data/data.csv，示例为模拟数据）：dataset, Baseline, Random forest, Boosting, Proposed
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


def demo_data():
    rng = np.random.default_rng(6)
    hard = rng.uniform(.55, .85, 10)
    return pd.DataFrame({"dataset": [f"Dataset {i + 1}" for i in range(10)], "Baseline": hard,
                         "Random forest": hard + rng.uniform(.02, .08, 10), "Boosting": hard + rng.uniform(.03, .12, 10),
                         "Proposed": hard + rng.uniform(.08, .14, 10)}).round(3)


def draw(data):
    methods = data.columns[1:]
    data = data.sort_values(methods[-1]).reset_index(drop=True)
    fig, ax = canvas(f"{methods[-1]} wins on {(data[methods].idxmax(axis=1) == methods[-1]).sum()} of {len(data)} datasets",
                     "R² by method; datasets sorted by the proposed model", (6.6, 5))
    ax.hlines(data.index, data[methods].min(axis=1), data[methods].max(axis=1), color=HAIR, lw=5)
    for i, name in enumerate(methods):
        last = name == methods[-1]
        ax.scatter(data[name], data.index, s=95 if last else 52, marker="osD^"[::-1][i % 4], zorder=3 + last,
                   color=[MUTED, PALETTE[1], PALETTE[2], PALETTE[0]][i % 4], edgecolor="white", label=name)
    ax.set(yticks=data.index, yticklabels=data["dataset"], xlabel="R²")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(-.02, 1), handletextpad=.2, columnspacing=1)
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
