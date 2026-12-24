"""模糊综合评价矩阵图

用模糊关系矩阵和合成结果展示各等级隶属度与最终评语。

数据列（data/data.csv，示例为模拟数据）：indicator, weight, Excellent, Good, Fair, Poor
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
    rng = np.random.default_rng(8)
    names = ["Teaching", "Facilities", "Research", "Service", "Campus"]
    return pd.DataFrame({"indicator": names, "weight": [.3, .2, .25, .15, .1]}).join(pd.DataFrame(
        rng.dirichlet((4, 5, 2.5, 1), 5), columns=["Excellent", "Good", "Fair", "Poor"]).round(3))


def draw(data):
    grades = data.columns[2:]
    R, w = data[grades].to_numpy(), data["weight"].to_numpy()
    result = w @ R / (w @ R).sum()
    fig, ax = canvas(f"Overall verdict: {grades[result.argmax()]} ({result.max():.0%} membership)", "Weighted-average composition B = W · R; row height follows indicator weight",
                     (7.2, 5), mosaic="r;b", height_ratios=[3, 1.1])
    edge = np.r_[0, np.cumsum(w)]
    for i, name in enumerate(data["indicator"]):
        for j in range(len(grades)):
            shade = SEQ(R[i, j] / R.max())
            ax["r"].add_patch(Rectangle((j, edge[i]), 1, w[i], fc=shade, ec="white", lw=2.5))
            ax["r"].text(j + .5, edge[i] + w[i] / 2, f"{R[i, j]:.2f}", ha="center", va="center", color=ink_on(shade))
        ax["r"].text(-.05, edge[i] + w[i] / 2, f"{name}  w = {w[i]:.2f}", ha="right", va="center")
    ax["r"].set(xlim=(0, len(grades)), ylim=(edge[-1], 0), yticks=[], xticks=np.arange(len(grades)) + .5, xticklabels=grades)
    ax["r"].xaxis.tick_top()
    bare(ax["r"])
    ax["b"].bar(np.arange(len(grades)) + .5, result, width=.62, color=[PALETTE[1] if v == result.max() else "#B8C6D2" for v in result])
    for j, v in enumerate(result):
        ax["b"].text(j + .5, v + .015, f"{v:.3f}", ha="center", weight="bold")
    ax["b"].text(-.05, result.max() / 2, "Result B", ha="right", va="center", weight="bold")
    ax["b"].set(xlim=(0, len(grades)), ylim=(0, result.max() * 1.25))
    ax["b"].axis("off")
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
