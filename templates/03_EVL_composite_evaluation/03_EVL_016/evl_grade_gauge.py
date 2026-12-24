"""分级仪表评价图

用半圆分级刻度与指针展示综合得分所处等级。

数据列（data/data.csv，示例为模拟数据）：system, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Polygon, Wedge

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
    return pd.DataFrame({"system": ["Water security", "Air quality", "Soil health"], "score": [72.4, 48.6, 86.1]})


def draw(data):
    cuts, names = [0, 40, 60, 75, 90, 100], ["Poor", "Fair", "Medium", "Good", "Excellent"]
    fig, axes = canvas("Soil is healthy, air needs attention", "Composite score on a graded 0-100 scale", (8.6, 3.5), ncols=len(data))
    for ax, row in zip(np.atleast_1d(axes), data.itertuples()):
        grade = min(np.searchsorted(cuts, row.score, "right") - 1, len(names) - 1)
        for k in range(len(names)):
            ax.add_patch(Wedge((0, 0), 1, 180 - 1.8 * cuts[k + 1] + .8, 180 - 1.8 * cuts[k] - .8, width=.16,
                               fc=PALETTE[0] if k == grade else "#DCE3E9", lw=0))
        for c in cuts:
            a = np.radians(180 - 1.8 * c)
            ax.text(1.12 * np.cos(a), 1.12 * np.sin(a), c, ha="center", va="center", size=7.5, color=MUTED)
        a = np.radians(180 - 1.8 * row.score)
        ax.add_patch(Polygon([(.8 * np.cos(a), .8 * np.sin(a)), (.52 * np.cos(a + .1), .52 * np.sin(a + .1)), (.52 * np.cos(a - .1), .52 * np.sin(a - .1))], fc=INK))
        ax.text(0, .12, f"{row.score:.1f}", ha="center", size=21, weight="bold")
        ax.text(0, -.04, names[grade], ha="center", color=PALETTE[0], weight="bold")
        ax.text(0, -.24, row.system, ha="center", color=MUTED)
        ax.set(xlim=(-1.2, 1.2), ylim=(-.3, 1.2), aspect="equal")
        ax.axis("off")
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
