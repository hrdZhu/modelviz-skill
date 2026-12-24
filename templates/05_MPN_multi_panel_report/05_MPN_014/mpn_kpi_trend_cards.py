"""指标卡与迷你趋势图

用大号数字、同比变化和迷你折线概括多个关键指标。

数据列（data/data.csv，示例为模拟数据）：quarter, Water use, Mt, Recycled, %, Leakage, %, Energy, GWh, Cost, M, Complaints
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
    rng = np.random.default_rng(14)
    q = [f"{y}Q{i}" for y in range(2021, 2026) for i in range(1, 5)]
    frame = {"quarter": q}
    for name, start, step, noise in (("Water use, Mt", 92, -.9, 1.3), ("Recycled, %", 31, 1.4, 1), ("Leakage, %", 17, -.35, .5), ("Energy, GWh", 58, .4, 1.6), ("Cost, M", 12.4, -.05, .3), ("Complaints", 140, -3, 7)):
        frame[name] = (start + step * np.arange(20) + rng.normal(0, noise, 20)).round(1)
    return pd.DataFrame(frame)


def draw(data):
    good = {"Recycled, %": 1}  # +1: higher is better; default -1: lower is better
    names = data.columns[1:]
    last = data[names].iloc[-1]
    change = last / data[names].iloc[-5] - 1
    better = np.array([change[n] * good.get(n, -1) > 0 for n in names])
    fig, axes = canvas(f"{better.sum()} of {len(names)} indicators improved over the year", f"Latest quarter {data['quarter'].iloc[-1]}; change versus the same quarter a year earlier", (8.6, 4.8), nrows=2, ncols=3)
    for ax, name, ok in zip(axes.flat, names, better):
        y, color = data[name].to_numpy(), PALETTE[2] if ok else PALETTE[3]
        x, low, span = np.arange(len(y)), y.min(), np.ptp(y)
        ax.fill_between(x, low - span * .1, y, color=color, alpha=.12, lw=0)
        ax.plot(x, y, color=color, lw=1.8)
        ax.scatter([x[-5], x[-1]], y[[-5, -1]], s=[24, 52], color=["white", color], edgecolor=color, zorder=3, clip_on=False)
        ax.set(ylim=(low - span * .1, low + span * 2.5), xlim=(0, len(y) - .4))
        ax.axis("off")
        ax.text(0, .98, name, transform=ax.transAxes, va="top", color=MUTED)
        ax.text(0, .85, f"{last[name]:g}", transform=ax.transAxes, va="top", size=21, weight="bold")
        ax.text(.98, .8, f"{'▲' if change[name] > 0 else '▼'} {abs(change[name]):.1%}", transform=ax.transAxes, va="top", ha="right", color=color, weight="bold")
        ax.plot([0, 1], [1.02, 1.02], color=HAIR, lw=1.2, transform=ax.transAxes, clip_on=False)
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
