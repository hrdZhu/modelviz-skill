"""地平线图

用折叠着色的地平线图在有限高度内比较多条时间序列。

数据列（data/data.csv，示例为模拟数据）：day, Station A, Station B, Station C, Station D, Station E, Station F, Station G, Station H, Station I
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from scipy import signal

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
    rng = np.random.default_rng(9)
    t = np.arange(260)
    front = 1.6 * np.exp(-((t - 150) / 12) ** 2)
    return pd.DataFrame({"day": t} | {f"Station {chr(65 + k)}": 1.1 * np.sin(2 * np.pi * (t - 6 * k) / 120) + np.roll(front, 7 * k) * 1.6 + .5 * signal.lfilter([1], [1, -.8], rng.normal(size=260)) for k in range(9)}).round(3)


def draw(data):
    bands, names = 3, list(data.columns[1:])
    Z = data[names]
    step = np.quantile(np.abs(Z), .995) / bands
    warm, cool = ["#F0BFB2", "#DB7F68", "#A5331F"], ["#BBD3E5", "#6E9FC6", "#1F5487"]
    fig, axes = canvas("The warm spell travels from station A to station I", f"Temperature anomaly folded into {bands} bands of {step:.1f} °C; red = above normal, blue = below (mirrored)", (8.8, 5.4), nrows=len(names), sharex=True)
    fig.get_layout_engine().set(h_pad=.01, hspace=0)
    x = data["day"]
    for ax, c in zip(axes, names):
        for sign, colors in ((1, warm), (-1, cool)):
            for b in range(bands):
                ax.fill_between(x, np.clip(sign * Z[c] - b * step, 0, step), color=colors[b], lw=0)
        ax.set(ylim=(0, step), yticks=[], xlim=(x.min(), x.max()))
        ax.text(-.01, .5, c, transform=ax.transAxes, ha="right", va="center", weight="bold")
        ax.text(1.01, .5, f"max {Z[c].max():+.1f}", transform=ax.transAxes, va="center", size=8.3, color=MUTED)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(HAIR)
        ax.tick_params(length=0)
    axes[-1].set_xlabel("Day")
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(cool[::-1] + warm, [f"< −{2 * step:.1f}", f"−{2 * step:.1f} to −{step:.1f}", f"−{step:.1f} to 0", f"0 to {step:.1f}", f"{step:.1f} to {2 * step:.1f}", f"> {2 * step:.1f}"])], loc="outside lower center", ncols=6, columnspacing=1.2)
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
