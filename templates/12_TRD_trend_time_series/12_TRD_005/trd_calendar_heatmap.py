"""日历热图

按周与星期排布的日历热图展示日尺度数据的全年变化。

数据列（data/data.csv，示例为模拟数据）：date, aqi
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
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
    rng = np.random.default_rng(4)
    d = pd.date_range("2022-01-01", "2023-12-31")
    s = d.dayofyear.to_numpy()
    v = 70 + 38 * np.cos((s - 10) / 365 * 2 * np.pi) - 9 * (d.dayofweek >= 5) + 18 * signal.lfilter([1], [1, -.6], rng.normal(size=len(d)))
    return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "aqi": v.clip(12).round(1)})


def draw(data):
    date = pd.to_datetime(data["date"])
    years = sorted(date.dt.year.unique())
    norm, limit = Normalize(data["aqi"].quantile(.01), data["aqi"].quantile(.99)), 100
    warm = LinearSegmentedColormap.from_list("air", ["#E9F2EE", "#9CCBC0", "#F3CF8E", "#DD7F4C", "#8E2F22"])
    fig, axes = canvas(f"Winter brings {np.mean(date[data['aqi'] > limit].dt.month.isin([11, 12, 1, 2])):.0%} of the polluted days", f"Daily air-quality index, one column per week; outlined cells exceed {limit}", (10, 1.5 + 1.75 * len(years)), nrows=len(years), squeeze=False)
    for ax, year in zip(axes[:, 0], years):
        keep = date.dt.year == year
        d, v = date[keep], data["aqi"][keep]
        week = (d.dt.dayofyear - 1 + pd.Timestamp(year, 1, 1).dayofweek) // 7
        for x, y, value in zip(week, d.dt.dayofweek, v):
            ax.add_patch(Rectangle((x - .45, y - .45), .9, .9, fc=warm(norm(value)), ec=INK if value > limit else "none", lw=.9))
        for month in range(1, 13):
            at = week[d.dt.month == month]
            ax.text(at.median(), -1, pd.Timestamp(year, month, 1).strftime("%b"), ha="center", size=8.5, color=MUTED)
        ax.set(xlim=(-.7, 53.7), ylim=(6.6, -1.5), yticks=[0, 2, 4, 6], yticklabels=["Mon", "Wed", "Fri", "Sun"], xticks=[], aspect="equal")
        bare(ax)
        panel(ax, f"{year}   mean {v.mean():.0f}, {(v > limit).sum()} days above {limit}")
    scale_bar(fig, plt.cm.ScalarMappable(norm, warm), axes, "Air-quality index", shrink=.8)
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
