"""李克特发散堆叠图

用以中立为中心的发散堆叠条展示问卷态度分布。

数据列（data/data.csv，示例为模拟数据）：question, Strongly disagree, Disagree, Neutral, Agree, Strongly agree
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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(21)
    questions = ["Easy to reach", "Fair pricing", "Clean stations", "On time", "Feels safe", "Clear signs"]
    rows = [[q, *rng.multinomial(300, rng.dirichlet(np.array([1, 2, 2, 3 + i % 4, 1 + i / 2]) * 3))] for i, q in enumerate(questions)]
    return pd.DataFrame(rows, columns=["question", "Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"])


def draw(data):
    table = data.set_index("question")
    share = table.div(table.sum(axis=1), axis=0) * 100
    levels, middle = list(share), share.shape[1] // 2
    share = share.loc[share[levels[middle + 1:]].sum(axis=1).sort_values().index]
    left = -(share[levels[:middle]].sum(axis=1) + share[levels[middle]] / 2)
    color = [PALETTE[3], "#E3A79B", "#DDE2E7", "#8FB3D1", PALETTE[0]]
    fig, ax = canvas("Riders value access more than price", "Share of 300 respondents; bars are centred on the neutral answer", (7.8, 4.4))
    base = left.copy()
    for k, level in enumerate(levels):
        ax.barh(share.index, share[level], left=base, height=.66, color=color[k], label=level)
        for y, (v, x) in enumerate(zip(share[level], base)):
            if v > 6:
                ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", size=8, color="white" if k in (0, 4) else INK)
        base = base + share[level]
    ax.axvline(0, color=INK, lw=.9)
    ax.set_xticks([])
    bare(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.legend(ncols=5, loc="lower center", bbox_to_anchor=(.45, .99), handlelength=.9, columnspacing=1)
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
