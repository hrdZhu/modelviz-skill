"""相关性分析堆叠条形图

用堆叠条形图展示多个因子在不同分组中的相关贡献或构成差异。

数据列（data/data.csv，示例为模拟数据）：region, factor, r2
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
    rng = np.random.default_rng(3)
    factors = ["Climate", "Soil", "Terrain", "Vegetation", "Human"]
    rows = [[z, f, v] for z in ["North", "East", "Central", "West", "South"]
            for f, v in zip(factors, rng.dirichlet((4, 3, 2, 3, 2)) * rng.uniform(.55, .85))]
    return pd.DataFrame(rows, columns=["region", "factor", "r2"]).round(3)


def draw(data):
    wide = data.pivot(index="region", columns="factor", values="r2")
    wide = wide[wide.mean().sort_values(ascending=False).index]
    wide = wide.loc[wide.sum(axis=1).sort_values().index]
    fig, ax = canvas("Explained variance by driver and region",
                     "Stacked relative importance (R²); regions sorted by total", (7.2, 4.2))
    left = np.zeros(len(wide))
    for i, name in enumerate(wide):
        value = wide[name].to_numpy()
        ax.barh(wide.index, value, left=left, height=.62, color=PALETTE[i], edgecolor="white", lw=1.6, label=name)
        for y, (v, x) in enumerate(zip(value, left)):
            if v > .055:
                ax.text(x + v / 2, y, f"{v:.2f}", ha="center", va="center", size=8, color=INK if i == 1 else "white")
        left += value
    for y, total in enumerate(left):
        ax.text(total + .012, y, f"{total:.2f}", va="center", weight="bold")
    ax.set(xlabel="Explained variance (R²)", xlim=(0, 1))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(0, 1), columnspacing=1.2, handlelength=1)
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
