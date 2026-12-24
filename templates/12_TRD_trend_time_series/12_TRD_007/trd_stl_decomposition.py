"""时间序列分解图

将时间序列分解为趋势、季节与残差并标注异常。

数据列（data/data.csv，示例为模拟数据）：date, value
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(6)
    t = np.arange(144)
    v = 200 + .9 * t + .004 * t ** 2 + (22 + .12 * t) * np.sin(2 * np.pi * t / 12) + 9 * np.cos(4 * np.pi * t / 12) + rng.normal(0, 6, 144)
    v[74:77] -= 55
    return pd.DataFrame({"date": pd.date_range("2012-01-01", periods=144, freq="MS").strftime("%Y-%m-%d"), "value": v.round(2)})


def draw(data):
    period, y, date = 12, data["value"].to_numpy(), pd.to_datetime(data["date"])
    t, weight, season = np.arange(len(y), dtype=float), np.ones(len(y)), np.zeros(len(y))

    def local(x, v, w, width):
        out = []
        for g in x:
            k = np.exp(-.5 * ((x - g) / width) ** 2) * w
            mx, mv = np.average(x, weights=k), np.average(v, weights=k)
            out.append(mv + (k * (x - mx) * (v - mv)).sum() / ((k * (x - mx) ** 2).sum() + 1e-9) * (g - mx))
        return np.array(out)

    for _ in range(6):  # STL-like loop: robust local-linear trend and slowly changing season
        trend = local(t, y - season, weight, 8)
        raw = np.empty(len(y))
        for m in range(period):
            i = np.arange(m, len(y), period)
            raw[i] = local(t[i], (y - trend)[i], weight[i], 3 * period)
        season = raw - local(t, raw, np.ones(len(y)), 8)
        resid = y - trend - season
        scale = 6 * np.median(np.abs(resid))
        weight = np.clip(1 - (resid / scale) ** 2, 1e-3, 1) ** 2
    odd = np.abs(resid) > 3.5 * 1.4826 * np.median(np.abs(resid))
    strength = [max(0, 1 - resid[~odd].var() / (resid + part)[~odd].var()) for part in (trend, season)]
    fig, axes = canvas(f"A steady rise with a strong yearly cycle and {odd.sum()} unusual months", f"Robust trend–season decomposition; strength of trend {strength[0]:.2f}, of season {strength[1]:.2f}; grey bar = same height in every panel", (8.4, 6.4), nrows=4, sharex=True, height_ratios=[1.5, 1.2, 1, 1])
    unit = np.ptp(resid)
    for ax, v, name, color in zip(axes, (y, trend, season, resid), ("Observed", "Trend", "Season", "Remainder"), (INK, *PALETTE[:3])):
        if name == "Remainder":
            ax.bar(date, v, width=24, color=np.where(odd, PALETTE[3], "#9FB4C4"))
            ax.axhline(0, color=INK, lw=.8)
        else:
            ax.plot(date, v, color=color, lw=1.9)
        middle = (np.max(v) + np.min(v)) / 2
        ax.plot([date.iloc[-1] + pd.Timedelta(days=100)] * 2, [middle - unit / 2, middle + unit / 2], color="#C3CDD6", lw=5, solid_capstyle="butt")
        ax.set_ylabel(name, weight="bold")
        ax.grid(axis="x")
    axes[0].scatter(date[odd], y[odd], s=34, color=PALETTE[3], edgecolor="white", zorder=3)
    axes[0].plot(date, trend, color=PALETTE[0], lw=1.2, ls="--")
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
