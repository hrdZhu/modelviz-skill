"""螺旋时间序列图

将长序列沿年度螺旋展开，突出周期性与长期漂移。

数据列（data/data.csv，示例为模拟数据）：year, month, anomaly
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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
    rng = np.random.default_rng(13)
    t = np.arange(12 * 30)
    v = signal.lfilter([1], [1, -.55], rng.normal(0, .16, 360)) + 1.5 * (t / 360) ** 1.7 - .25
    return pd.DataFrame({"year": 1995 + t // 12, "month": t % 12 + 1, "anomaly": v.round(3)})


def draw(data):
    t = np.arange(len(data))
    angle, turn = 2 * np.pi * t / 12, 1 / 12
    base = 6 + t * turn
    limit = data["anomaly"].abs().quantile(.99)
    fig, ax = canvas(f"The last five years average {data['anomaly'].iloc[-60:].mean():+.1f} °C above the reference", "One turn = one year, from the centre outwards; bar colour = monthly temperature anomaly", (6.8, 6.6), subplot_kw={"projection": "polar"})
    ax.set(theta_offset=np.pi / 2, theta_direction=-1)
    cmap = DIV.reversed()
    ax.bar(angle, .9, bottom=base, width=2 * np.pi / 12 * .97, color=cmap(Normalize(-limit, limit)(data["anomaly"])), lw=0)
    first, last = data["year"].iloc[0], data["year"].iloc[-1]
    for y in range(first, last + 1, 5):
        ax.text(0, 6.45 + (y - first), y, ha="center", va="center", size=7.5, weight="bold", bbox={"fc": "white", "ec": "none", "alpha": .8, "pad": .8})
    top = base[-1] + 1.2
    for m in range(12):
        ax.text(2 * np.pi * m / 12, top + 1.6, pd.Timestamp(2000, m + 1, 1).strftime("%b"), ha="center", va="center", color=MUTED)
    ax.set_ylim(0, top + 2)
    ax.set_axis_off()
    ax.text(0, 0, f"{first}–\n{last}", ha="center", va="center", size=11, weight="bold")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-limit, limit), cmap), ax, "Anomaly, °C", shrink=.5)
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
