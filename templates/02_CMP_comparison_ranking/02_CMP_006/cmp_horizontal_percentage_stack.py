"""横轴百分比堆叠图

用横向百分比堆叠条形图和连接线展示不同分组的组成比例。

数据列（data/data.csv，示例为模拟数据）：group, level, count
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
    rng = np.random.default_rng(6)
    kinds = ["Strongly low", "Low", "Medium", "High"]
    rows = [[f"Plan {p}", k, v] for i, p in enumerate("ABCDEF")
            for k, v in zip(kinds, rng.multinomial(400, rng.dirichlet((9 - i, 7, 6, 2 + 2 * i))))]
    return pd.DataFrame(rows, columns=["group", "level", "count"])


def draw(data):
    wide = data.pivot(index="group", columns="level", values="count")[data["level"].unique()]
    share = wide.div(wide.sum(axis=1), axis=0) * 100
    edge = np.c_[np.zeros(len(share)), share.cumsum(axis=1)]
    shades = SEQ(np.linspace(.12, .95, share.shape[1]))
    fig, ax = canvas("High ratings grow from plan A to plan F", "Share of 400 responses per plan, %", (7.2, 4.6))
    half, y = .27, -np.arange(len(share))
    for k, name in enumerate(share):
        ax.barh(y, share[name], left=edge[:, k], height=2 * half, color=shades[k], label=name)
        for i, v in enumerate(share[name]):
            if v > 5:
                ax.text(edge[i, k] + v / 2, y[i], f"{v:.0f}", ha="center", va="center", size=8.5, color=ink_on(shades[k]))
        for i in range(len(share) - 1):
            ax.plot(edge[[i, i + 1], k + 1], [y[i] - half, y[i + 1] + half], color="#9AA5B1", lw=.8)
    ax.set(yticks=y, yticklabels=share.index, xticks=[], xlim=(0, 100))
    bare(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, .98), handlelength=1)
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
