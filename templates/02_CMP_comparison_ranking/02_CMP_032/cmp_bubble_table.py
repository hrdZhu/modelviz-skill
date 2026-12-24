"""气泡表格图

用气泡大小和颜色把二维交叉表变成易扫读的矩阵。

数据列（data/data.csv，示例为模拟数据）：disease, month, cases
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(16)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = [[s, m, max(1, a * (1 + np.sin((i - p) / 12 * 2 * np.pi)) + rng.normal(0, 3))]
            for s, a, p in (("Dengue", 30, 5), ("Influenza", 34, 10), ("Measles", 14, 1), ("Cholera", 18, 4), ("Malaria", 24, 6))
            for i, m in enumerate(months)]
    return pd.DataFrame(rows, columns=["disease", "month", "cases"]).round(1)


def draw(data):
    wide = data.pivot(index="disease", columns="month", values="cases")[data["month"].unique()]
    wide = wide.loc[wide.sum(axis=1).sort_values(ascending=False).index]
    peak = wide.to_numpy().max()
    fig, ax = canvas("Each disease has its own season", "Circle area = monthly cases per 100,000; ring marks the annual peak", (8, 4.2))
    for i, row in enumerate(wide.to_numpy()):
        ax.scatter(range(len(row)), [i] * len(row), s=row / peak * 640, color=SEQ(.2 + .75 * row / peak), lw=0)
        ax.scatter(row.argmax(), i, s=row.max() / peak * 640 + 130, facecolor="none", edgecolor=PALETTE[3], lw=1.8)
        for j, v in enumerate(row):
            if v > peak * .3:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", size=8, color=ink_on(SEQ(.2 + .75 * v / peak)))
    ax.set(xticks=range(wide.shape[1]), xticklabels=wide.columns, yticks=range(len(wide)), yticklabels=wide.index,
           ylim=(len(wide) - .4, -.6), xlim=(-.7, wide.shape[1] - .3))
    ax.xaxis.tick_top()
    bare(ax)
    ax.tick_params(labelcolor=INK)
    ax.hlines(np.arange(len(wide) - 1) + .5, -.7, wide.shape[1] - .3, color=HAIR, lw=.8)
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
