"""帕累托主次因素图

用降序条形和累计占比识别造成大部分影响的关键因素。

数据列（data/data.csv，示例为模拟数据）：cause, count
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
    return pd.DataFrame({"cause": ["Leak", "Wear", "Voltage", "Sensor", "Operator", "Software", "Heat", "Dust", "Other"],
                         "count": [148, 112, 61, 38, 25, 17, 11, 8, 6]})


def draw(data):
    data = data.sort_values("count", ascending=False).reset_index(drop=True)
    total = data["count"].cumsum() / data["count"].sum() * 100
    vital = int((total < 80).sum()) + 1
    fig, (top, low) = canvas(f"{vital} of {len(data)} causes explain {total[vital - 1]:.0f}% of failures",
                             "Cumulative share above, individual counts below", (6.8, 5), nrows=2, sharex=True, height_ratios=[1, 1.6])
    top.plot(total.index, total, color=INK, marker="o", ms=5, mec="white")
    top.fill_between(total.index[:vital], total[:vital], color=PALETTE[3], alpha=.15, lw=0)
    top.axhline(80, color=PALETTE[3], ls="--", lw=1)
    top.text(len(data) - .6, 78, "80%", ha="right", va="top", color=PALETTE[3])
    top.set(ylim=(0, 106), ylabel="Cumulative %")
    low.bar(data.index, data["count"], width=.7, color=np.where(data.index < vital, PALETTE[3], "#B9C3CC"))
    for x, v in data["count"].items():
        low.text(x, v + 2, v, ha="center", size=8.5)
    low.set(xticks=data.index, xticklabels=data["cause"], ylabel="Failures")
    low.tick_params(axis="x", length=0, labelcolor=INK)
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
