"""基准指数对比图

将不同量纲的序列换算为以基期为 100 的指数后比较增速。

数据列（data/data.csv，示例为模拟数据）：year, GDP, Energy use, Emissions, Population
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
    rng = np.random.default_rng(23)
    years = np.arange(2010, 2026)
    grow = {"GDP": (520, .062), "Energy use": (88, .028), "Emissions": (41, .009), "Population": (14.2, .004)}
    return pd.DataFrame({"year": years} | {k: a * np.cumprod(np.r_[1, 1 + r + rng.normal(0, .012, 15)]) for k, (a, r) in grow.items()}).round(3)


def draw(data):
    index = data.set_index("year")
    index = index / index.iloc[0] * 100
    fig, ax = canvas("Output decouples from emissions", f"Index, {index.index[0]} = 100", (7, 4.5))
    ax.axhline(100, color=INK, lw=1)
    last = index.iloc[-1].sort_values()
    spots = last.to_numpy(float).copy()
    for i in range(1, len(spots)):
        spots[i] = max(spots[i], spots[i - 1] + np.ptp(index.to_numpy()) * .055)
    for i, name in enumerate(index):
        ax.plot(index.index, index[name], color=PALETTE[i], lw=2.4)
        ax.scatter(index.index[-1], last[name], s=40, color=PALETTE[i], zorder=3)
        ax.text(index.index[-1] + .4, spots[last.index.get_loc(name)], f"{name}  {last[name]:.0f}", va="center", weight="bold", size=8.8)
    ax.set(xlim=(index.index[0], index.index[-1] + 4), ylabel="Index", xticks=index.index[::5])
    ax.grid(axis="y")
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
