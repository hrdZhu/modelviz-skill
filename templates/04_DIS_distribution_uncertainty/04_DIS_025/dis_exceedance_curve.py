"""超越概率与重现期图

用对数坐标超越概率曲线外推极端事件的重现期水平。

数据列（data/data.csv，示例为模拟数据）：year, peak
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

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
    rng = np.random.default_rng(25)
    return pd.DataFrame({"year": np.arange(1961, 2026), "peak": stats.genextreme.rvs(-.08, 180, 45, 65, random_state=rng).round(1)})


def draw(data):
    value = np.sort(data["peak"])[::-1]
    n = len(value)
    period = np.geomspace(1.02, 500, 200)
    shape = stats.genextreme.fit(value)
    line = stats.genextreme.isf(1 / period, *shape)
    boot = []
    for seed in range(120):
        sample = stats.genextreme.rvs(*shape, size=n, random_state=seed)
        boot.append(stats.genextreme.isf(1 / period, *stats.genextreme.fit(sample, shape[0], loc=shape[1], scale=shape[2])))
    low, high = np.nanquantile(boot, [.05, .95], axis=0)
    century = stats.genextreme.isf(.01, *shape)
    fig, ax = canvas(f"The 100-year peak is about {century:.0f} mm", "Annual maxima with a GEV fit and 90% parametric-bootstrap band", (6.8, 4.6))
    ax.fill_between(period, low, high, color=PALETTE[0], alpha=.15, lw=0)
    ax.plot(period, line, color=PALETTE[0], lw=2.2)
    ax.scatter((n + .12) / (np.arange(1, n + 1) - .44), value, s=22, color=INK, zorder=3, lw=0)
    ax.plot([100, 100, 1.02], [value.min() * .8, century, century], color=PALETTE[3], lw=1, ls="--")
    ax.scatter(100, century, s=80, color=PALETTE[3], edgecolor="white", zorder=4)
    ax.set(xscale="log", xlim=(1.02, 500), ylim=(value.min() * .8, high.max() * 1.02), xlabel="Return period, years", ylabel="Peak daily rainfall, mm")
    ax.set_xticks([2, 5, 10, 25, 50, 100, 500], [2, 5, 10, 25, 50, 100, 500])
    ax.minorticks_off()
    ax.grid()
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
