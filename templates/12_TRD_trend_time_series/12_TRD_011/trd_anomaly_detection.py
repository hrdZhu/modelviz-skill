"""时序异常检测图

用稳健控制带标记时间序列中的异常点并展示偏离得分。

数据列（data/data.csv，示例为模拟数据）：hour, value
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
    rng = np.random.default_rng(10)
    t = np.arange(24 * 14)
    v = 50 + 18 * np.sin(2 * np.pi * (t - 7) / 24) + .02 * t + rng.normal(0, 2.4, len(t))
    v[[61, 140, 141, 142, 230, 290]] += [24, -22, -26, -21, 19, -20]
    return pd.DataFrame({"hour": t, "value": v.round(2)})


def draw(data):
    period, cut = 24, 4
    t, y = data["hour"].to_numpy(), data["value"].to_numpy()
    day = pd.Series(y).rolling(period, center=True, min_periods=period).median().bfill().ffill().to_numpy()
    shape = pd.Series(y - day).groupby(t % period).transform("median").to_numpy()
    base = day + shape
    resid = y - base
    scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    score = resid / scale
    odd = np.abs(score) > cut
    events = (odd & ~np.r_[False, odd[:-1]]).sum()
    fig, (ax, low) = canvas(f"{odd.sum()} abnormal hours form {events} separate events", f"Band = expected daily pattern ± {cut} robust standard deviations; lower panel = deviation score", (8.8, 5), nrows=2, sharex=True, height_ratios=[2.2, 1])
    ax.fill_between(t, base - cut * scale, base + cut * scale, color="#DFE9F1", lw=0, label="expected range")
    ax.plot(t, y, color=PALETTE[0], lw=1.2, label="observed")
    ax.scatter(t[odd], y[odd], s=60, color=PALETTE[3], edgecolor="white", lw=1.2, zorder=3, label="anomaly")
    ax.set_ylabel("Water use, m³/h")
    ax.set_ylim(None, y.max() * 1.16)
    ax.legend(ncols=3, loc="upper right")
    low.vlines(t, 0, score, color=np.where(odd, PALETTE[3], "#B7C4CF"), lw=np.where(odd, 2.6, 1))
    for s in (-cut, cut):
        low.axhline(s, color=INK, lw=.9, ls="--")
    low.set(xlabel="Hour", ylabel="Robust z-score", xlim=(0, t[-1]), xticks=np.arange(0, t[-1] + 2, 48))
    ax.grid(axis="x")
    low.grid(axis="x")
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
