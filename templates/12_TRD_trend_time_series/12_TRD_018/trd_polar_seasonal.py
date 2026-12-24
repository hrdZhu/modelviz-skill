"""极坐标季节变化图

用极坐标曲线叠加多年季节循环，突出最近年份的偏离。

数据列（data/data.csv，示例为模拟数据）：year, week, extent
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(15)
    rows = []
    for y in range(1994, 2025):
        k = (y - 1994) / 30
        for w in range(52):
            s = np.cos(2 * np.pi * (w - 10) / 52)
            rows.append([y, w + 1, 11 + 4.4 * s - k * (1.7 - .9 * s) + rng.normal(0, .1)])
    return pd.DataFrame(rows, columns=["year", "week", "extent"]).round(3)


def draw(data):
    wide = data.pivot(index="week", columns="year", values="extent")
    angle = 2 * np.pi * np.arange(len(wide) + 1) / len(wide)
    close = lambda v: np.r_[v, v[0]]
    years = wide.columns
    low = wide.min()
    fig, ax = canvas(f"The seasonal minimum shrank from {low.iloc[:5].mean():.1f} to {low.iloc[-5:].mean():.1f} million km²", f"One ring per year ({years[0]}–{years[-1]}), light = early, dark = recent; red = latest year; distance from centre = extent", (6.8, 6.4), subplot_kw={"projection": "polar"})
    ax.set(theta_offset=np.pi / 2, theta_direction=-1)
    for i, y in enumerate(years[:-1]):
        ax.plot(angle, close(wide[y].to_numpy()), color=SEQ(.12 + .8 * i / len(years)), lw=1)
    latest = wide[years[-1]].to_numpy()
    ax.plot(angle, close(latest), color=PALETTE[3], lw=2.8)
    k = latest.argmin()
    ax.scatter(angle[k], latest[k], s=70, color=PALETTE[3], edgecolor="white", zorder=4)
    ax.annotate(f"minimum\n{latest[k]:.1f}", (angle[k], latest[k]), (angle[k], latest[k] * .45), ha="center", va="center", weight="bold")
    ax.set_xticks(2 * np.pi * np.arange(12) / 12, [pd.Timestamp(2000, m + 1, 1).strftime("%b") for m in range(12)])
    ax.set(yticks=[5, 10, 15], ylim=(0, wide.to_numpy().max() * 1.03))
    ax.set_yticklabels(["5", "10", "15"], size=8)
    ax.set_rlabel_position(80)
    ax.spines["polar"].set_visible(False)
    ax.tick_params(axis="x", labelcolor=INK)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(years[0], years[-1]), SEQ), ax, "Year", shrink=.45, pad=.08)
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
