"""堆叠面积构成图

用总量与占比双面板堆叠面积图展示构成随时间的变化。

数据列（data/data.csv，示例为模拟数据）：year, Coal, Oil, Gas, Nuclear, Hydro, Wind and solar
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
    t = np.arange(1990, 2025)
    s = lambda c, w: 1 / (1 + np.exp(-(t - c) / w))
    rng = np.random.default_rng(12)
    base = {"Coal": 42 + 30 * s(2005, 4) - 34 * s(2018, 3.5), "Oil": 26 + .3 * (t - 1990), "Gas": 10 + 18 * s(2010, 6), "Nuclear": 5 + 5 * s(2014, 5), "Hydro": 9 + .22 * (t - 1990), "Wind and solar": 52 * s(2020, 3.6)}
    return pd.DataFrame({"year": t} | {k: v + rng.normal(0, .35, 35) for k, v in base.items()}).clip(lower=0).round(2)


def draw(data):
    x, parts = data["year"], data.drop(columns="year")
    share = parts.div(parts.sum(axis=1), axis=0) * 100
    gain = share.iloc[-1] - share.iloc[0]
    fig, (left, right) = canvas(f"{gain.idxmax()} rose to {share[gain.idxmax()].iloc[-1]:.0f}% of supply", f"Left: total energy supply; right: share by source, with the change since {x.iloc[0]} in percentage points", (9.8, 4.7), ncols=2)
    shades = [PALETTE[k] for k in (6, 3, 1, 4, 7, 2)]
    for ax, frame in ((left, parts), (right, share)):
        ax.stackplot(x, frame.T, colors=shades, alpha=.92, edgecolor="white", lw=.9)
        ax.set_xlim(x.iloc[0], x.iloc[-1])
    left.set_ylabel("Energy supply, EJ")
    left.plot(x, parts.sum(axis=1), color=INK, lw=1.8)
    left.annotate(f"{parts.iloc[-1].sum():.0f}", (x.iloc[-1], parts.iloc[-1].sum()), (0, 5), textcoords="offset points", ha="right", weight="bold")
    middle = share.iloc[-1].cumsum() - share.iloc[-1] / 2
    for c in parts:
        right.text(x.iloc[-1] + .7, middle[c], f"{c}  {share[c].iloc[-1]:.0f}% ({gain[c]:+.0f})", va="center", weight="bold" if c == gain.idxmax() else "normal")
    right.set(ylabel="Share, %", ylim=(0, 100))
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
