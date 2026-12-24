"""子弹图

用分级底色、实际值条和目标线展示多个指标的达标情况。

数据列（data/data.csv，示例为模拟数据）：indicator, actual, target, fair, good, limit
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    return pd.DataFrame({"indicator": ["Recycling rate", "Green area", "Clean water", "Transit use", "Air quality"],
                         "actual": [62, 41, 94, 48, 77], "target": [70, 40, 95, 60, 80], "fair": [40, 25, 80, 35, 55],
                         "good": [60, 38, 92, 55, 75], "limit": [90, 60, 100, 80, 100]})


def draw(data):
    met = data["actual"] >= data["target"]
    fig, axes = canvas(f"{met.sum()} of {len(data)} indicators meet the target",
                       "Bar = actual, marker = target, shading = poor / fair / good bands", (7.2, 4.6), nrows=len(data))
    for ax, (i, row) in zip(axes, data.iterrows()):
        for start, stop, shade in ((0, row["fair"], "#D5DCE3"), (row["fair"], row["good"], "#E4E9EE"), (row["good"], row["limit"], "#F1F4F7")):
            ax.barh(0, stop - start, left=start, height=.9, color=shade)
        color = PALETTE[2] if met[i] else PALETTE[0]
        ax.barh(0, row["actual"], height=.34, color=color)
        ax.plot([row["target"]] * 2, [-.33, .33], color=PALETTE[3], lw=3, solid_capstyle="butt")
        ax.set(xlim=(0, row["limit"]), yticks=[0], yticklabels=[row["indicator"]])
        ax.text(1.015, .5, f"{row['actual']} / {row['target']}", transform=ax.transAxes, va="center",
                weight="bold" if met[i] else "normal")
        bare(ax)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.tick_params(axis="x", labelsize=7.5)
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
