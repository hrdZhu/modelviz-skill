"""均值变化小提琴图

用多面板小提琴图展示多组数据分布形态和均值变化。

数据列（data/data.csv，示例为模拟数据）：panel, week, value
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


def demo_data():
    rng = np.random.default_rng(3)
    rows = [[p, w, rng.normal(m + s * w / 4 + 2 * np.sin(w / 2), 3.4)] for p, m, s in (("Drug A", 40, -4.5), ("Drug B", 40, -2), ("Placebo", 40, -.4))
            for w in (0, 2, 4, 8, 12) for _ in range(60)]
    return pd.DataFrame(rows, columns=["panel", "week", "value"]).round(2)


def draw(data):
    names, weeks = data["panel"].unique(), np.sort(data["week"].unique())
    fig, axes = canvas("Drug A keeps lowering the score through week 12", "Violins show each visit; the line joins group means; label = change from baseline",
                       (8.6, 4.2), ncols=len(names), sharey=True)
    for i, (ax, name) in enumerate(zip(axes, names)):
        block = [data.query("panel == @name and week == @w")["value"].to_numpy() for w in weeks]
        body = ax.violinplot(block, positions=range(len(weeks)), widths=.82, showextrema=False)
        for shape in body["bodies"]:
            shape.set(facecolor=PALETTE[i], alpha=.28, lw=0)
        mean = np.array([b.mean() for b in block])
        ax.axhline(mean[0], color=MUTED, lw=.9, ls=":")
        ax.plot(mean, color=PALETTE[i], marker="o", ms=7, mec="white")
        ax.annotate(f"{mean[-1] - mean[0]:+.1f}", (len(weeks) - 1, mean[-1]), (0, -20), textcoords="offset points", ha="center", weight="bold")
        ax.set(xticks=range(len(weeks)), xticklabels=weeks, xlabel="Week")
        panel(ax, name)
        ax.grid(axis="y")
    axes[0].set_ylabel("Symptom score")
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
