"""时间序列诊断报告图

组合展示原始序列、季节轮廓、年际变化和自相关。

数据列（data/data.csv，示例为模拟数据）：date, demand
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(7)
    t = np.arange(144)
    return pd.DataFrame({"date": pd.date_range("2013-01-01", periods=144, freq="MS").strftime("%Y-%m-%d"),
                         "demand": (210 + .75 * t + 38 * np.sin((t - 3) / 6 * np.pi) + rng.normal(0, 9, 144)).round(2)})


def draw(data):
    date, y = pd.to_datetime(data["date"]), data["demand"].to_numpy()
    table = pd.DataFrame({"y": y, "year": date.dt.year, "month": date.dt.month})
    fig, ax = canvas("Demand climbs steadily and peaks in midsummer", "Monthly series, seasonal profile, year-month heat map and autocorrelation", (9, 5.8), mosaic="sss;pha", height_ratios=[1.1, 1])
    ax["s"].plot(date, y, color="#9DB9D2", lw=1.2)
    ax["s"].plot(date, pd.Series(y).rolling(12, center=True).mean(), color=PALETTE[0], lw=2.6)
    ax["s"].set_ylabel("Demand, GWh")
    ax["s"].grid(axis="y")
    panel(ax["s"], "a  Series and 12-month moving average")
    offset = table["y"] - table.groupby("year")["y"].transform("mean")
    q = offset.groupby(table["month"]).quantile([.1, .5, .9]).unstack()
    ax["p"].fill_between(q.index, q[.1], q[.9], color=PALETTE[1], alpha=.25, lw=0)
    ax["p"].plot(q.index, q[.5], color=PALETTE[1], marker="o", ms=4)
    ax["p"].axhline(0, color=INK, lw=.8)
    ax["p"].set(xlabel="Month", ylabel="Deviation from year mean", xticks=[1, 4, 7, 10])
    panel(ax["p"], "b  Seasonal profile")
    wide = table.pivot(index="year", columns="month", values="y")
    mesh = ax["h"].pcolormesh(wide.columns, wide.index, wide, cmap=SEQ, edgecolor="white", lw=.6)
    ax["h"].invert_yaxis()
    ax["h"].set(xlabel="Month", xticks=[1, 4, 7, 10])
    bare(ax["h"])
    scale_bar(fig, mesh, ax["h"], "", shrink=.9)
    panel(ax["h"], "c  Year by month")
    z = signal.detrend(y)
    acf = np.correlate(z, z, "full")[len(z) - 1:][:37] / (z @ z)
    limit = 1.96 / np.sqrt(len(z))
    ax["a"].axhspan(-limit, limit, color=HAIR, lw=0)
    ax["a"].vlines(range(37), 0, acf, color=np.where(np.abs(acf) > limit, PALETTE[0], MUTED), lw=2)
    ax["a"].axhline(0, color=INK, lw=.8)
    ax["a"].set(xlabel="Lag, months", xticks=[0, 12, 24, 36], ylabel="ACF (detrended)")
    panel(ax["a"], "d  Autocorrelation")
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
