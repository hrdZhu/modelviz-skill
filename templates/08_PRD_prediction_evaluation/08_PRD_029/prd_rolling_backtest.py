"""滚动回测评估图

展示滚动起点回测的预测轨迹与各折误差。

数据列（data/data.csv，示例为模拟数据）：period, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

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
    rng = np.random.default_rng(29)
    t = np.arange(150)
    y = 100 + .3 * t + 14 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, 150)
    y[96:] += 16
    return pd.DataFrame({"period": t, "value": y.round(2)})


def draw(data):
    period, horizon, first = 12, 12, 60
    t, y = data["period"].to_numpy(), data["value"].to_numpy()
    w = 2 * np.pi * t[:, None] * np.arange(1, 3) / period
    A = np.c_[np.ones(len(t)), t, np.cos(w), np.sin(w)]
    runs = []
    for start in range(first, len(y) - horizon + 1, horizon):
        train, test = slice(start - first, start), slice(start, start + horizon)
        runs.append((test, A[test] @ np.linalg.lstsq(A[train], y[train], rcond=None)[0]))
    mape = np.array([np.abs(p / y[s] - 1).mean() for s, p in runs]) * 100
    worst = mape.argmax()
    fig, (top, low) = canvas(f"Error jumps to {mape[worst]:.0f}% at the level shift, then recovers", f"Rolling origin: train on {first} periods, forecast {horizon}, move on", (8, 5), nrows=2, sharex=True, height_ratios=[2.2, 1])
    top.plot(t, y, color="#9FB0BF", lw=1.6)
    for k, (s, p) in enumerate(runs):
        color = PALETTE[3] if k == worst else PALETTE[0]
        top.plot(t[s], p, color=color, lw=2.4)
        top.axvspan(s.start - .5, s.stop - .5, color="#F3F6F8" if k % 2 else "white", lw=0, zorder=0)
        low.bar((s.start + s.stop - 1) / 2, mape[k], width=horizon * .8, color=color)
        low.text((s.start + s.stop - 1) / 2, mape[k] + .3, f"{mape[k]:.1f}", ha="center", size=8.5)
    top.set_ylabel("Value")
    top.legend(handles=[Line2D([], [], color="#9FB0BF", label="Observed"), Line2D([], [], color=PALETTE[0], lw=2.4, label="Forecast"), Line2D([], [], color=PALETTE[3], lw=2.4, label="Worst window")], loc="upper left", ncols=3)
    low.axhline(mape.mean(), color=INK, lw=1, ls="--")
    low.set(ylabel="MAPE, %", xlabel="Period", ylim=(0, mape.max() * 1.2), xlim=(0, t[-1] + 1))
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
