"""预测扇形图

用逐级置信带展示未来预测的不确定性扩散。

数据列（data/data.csv，示例为模拟数据）：date, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(17)
    t = np.arange(96)
    y = 60 + .35 * t + 8 * np.sin(2 * np.pi * t / 12) + signal.lfilter([1], [1, -.6], rng.normal(0, 1.6, 96))
    return pd.DataFrame({"date": pd.date_range("2018-01-01", periods=96, freq="MS").strftime("%Y-%m-%d"), "value": y.round(2)})


def draw(data):
    horizon, period = 24, 12
    y, n = data["value"].to_numpy(), len(data)
    date = pd.to_datetime(data["date"])
    future = pd.date_range(date.iloc[-1], periods=horizon + 1, freq="MS")
    t = np.arange(n + horizon)
    w = 2 * np.pi * t[:, None] * np.arange(1, 4) / period
    A = np.c_[np.ones(len(t)), t, np.cos(w), np.sin(w)]
    e = y - A[:n] @ np.linalg.lstsq(A[:n], y, rcond=None)[0]
    phi = (e[1:] @ e[:-1]) / (e[:-1] @ e[:-1])
    shock = (e[1:] - phi * e[:-1])
    rng = np.random.default_rng(0)
    paths = []
    for _ in range(600):  # residual bootstrap with refitted trend, season and AR(1) error
        noise = signal.lfilter([1], [1, -phi], rng.choice(shock, n + 30))[30:]
        beta = np.linalg.lstsq(A[:n], A[:n] @ np.linalg.lstsq(A[:n], y, rcond=None)[0] + noise, rcond=None)[0]
        tail = signal.lfilter([1], [1, -phi], rng.choice(shock, horizon), zi=[phi * e[-1]])[0]
        paths.append(A[n:] @ beta + tail)
    paths = np.c_[np.full(600, y[-1]), paths]
    fig, ax = canvas(f"Expected level in two years: {np.median(paths[:, -1]):.0f} ({np.quantile(paths[:, -1], .1):.0f} to {np.quantile(paths[:, -1], .9):.0f})", "Trend + harmonic season + AR(1); bands hold 50, 80 and 95% of simulated futures", (7.8, 4.4))
    ax.plot(date, y, color=INK, lw=1.6)
    for level, alpha in ((.95, .16), (.8, .22), (.5, .32)):
        low, high = np.quantile(paths, [(1 - level) / 2, (1 + level) / 2], axis=0)
        ax.fill_between(future, low, high, color=PALETTE[0], alpha=alpha, lw=0)
    ax.plot(future, np.median(paths, 0), color=PALETTE[0], lw=2.2)
    ax.axvline(date.iloc[-1], color=MUTED, lw=1, ls="--")
    ax.text(date.iloc[-1], ax.get_ylim()[1], "observed  ", ha="right", va="top", color=MUTED)
    ax.text(date.iloc[-1], ax.get_ylim()[1], "  forecast", va="top", color=PALETTE[0], weight="bold")
    ax.set_ylabel("Demand")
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
