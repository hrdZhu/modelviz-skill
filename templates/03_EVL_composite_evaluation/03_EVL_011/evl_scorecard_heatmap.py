"""综合评分表热图

用按指标独立着色的评分表和总分条汇总多方案评价结果。

数据列（data/data.csv，示例为模拟数据）：Economy, Ecology, Transport, Housing, Health, Culture, city
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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
    rng = np.random.default_rng(11)
    return pd.DataFrame(rng.integers(45, 99, (9, 6)), columns=["Economy", "Ecology", "Transport", "Housing", "Health", "Culture"]
                        ).assign(city=[f"City {c}" for c in "ABCDEFGHI"])


def draw(data):
    score = data.set_index("city")
    total = score.mean(axis=1).sort_values(ascending=False)
    score = score.loc[total.index]
    fig, ax = canvas(f"{total.index[0]} leads with {total.iloc[0]:.1f} points", "Scores out of 100; dark = best in column, ring = column winner", (7.8, 5), mosaic="hb", width_ratios=[3.4, 1.2])
    rank = score.rank(pct=True).to_numpy()
    for (i, j), v in np.ndenumerate(score.to_numpy()):
        shade = SEQ(.05 + .75 * rank[i, j] ** 1.5)
        ax["h"].scatter(j, i, s=720, color=shade, edgecolor=PALETTE[1] if v == score.iloc[:, j].max() else "none", lw=2.4)
        ax["h"].text(j, i, v, ha="center", va="center", size=9, color=ink_on(shade))
    ax["h"].set(xticks=range(score.shape[1]), xticklabels=score.columns, yticks=range(len(score)), yticklabels=[f"{i + 1}  {c}" for i, c in enumerate(score.index)],
                xlim=(-.6, score.shape[1] - .4), ylim=(len(score) - .45, -.55))
    ax["h"].xaxis.tick_top()
    bare(ax["h"])
    ax["h"].tick_params(labelcolor=INK)
    ax["b"].barh(range(len(total)), total, height=.5, color=np.where(np.arange(len(total)) < 3, PALETTE[0], "#B8C6D2"))
    for i, v in enumerate(total):
        ax["b"].text(v + 1.5, i, f"{v:.1f}", va="center", weight="bold")
    ax["b"].set(ylim=(len(score) - .45, -.55), xlim=(0, 118), yticks=[], xticks=[])
    ax["b"].set_title("Mean score", size=9.5)
    bare(ax["b"])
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
