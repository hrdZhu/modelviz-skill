"""3D条带图

用三维条带折线展示多个类别随时间或序列变化的趋势。

数据列（data/data.csv，示例为模拟数据）：year, series, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import PchipInterpolator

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(13)
    names = ["Hainan", "Yunnan", "Guizhou", "Hunan", "Hubei", "Henan", "Shanxi", "Hebei", "Liaoning", "Jilin", "Heilongjiang"]
    years = np.arange(2004, 2025)
    rows = [[y, s, 14 + 5.4 * i + 5 * np.sin((y - 2004) / 2.6 + i * .7) + .16 * (i + 1) * (y - 2004) + rng.normal(0, 1)] for i, s in enumerate(names) for y in years]
    return pd.DataFrame(rows, columns=["year", "series", "value"]).round(2)


def draw(data):
    table = data.pivot(index="year", columns="series", values="value")[data["series"].unique()]
    rise = table.iloc[-1] - table.iloc[0]
    fig, ax = canvas(f"{rise.idxmax()} gained the most, {rise.max():.0f} points", "Ribbon height and colour = index value; curtains drop to the floor; depth separates provinces", (8, 7), subplot_kw={"projection": "3d"})
    names, year = list(table), table.index.to_numpy(float)
    dawn = LinearSegmentedColormap.from_list("dawn", ["#23316B", "#2C7FA6", "#5EC0A4", "#F3DB74", "#EF8A4A", "#B6264F"])
    norm = Normalize(table.min().min(), table.max().max())
    for i, name in reversed(list(enumerate(names))):
        t = np.linspace(year[0], year[-1], 121)
        z = PchipInterpolator(year, table[name])(t)
        ax.plot_surface(np.c_[t, t], np.tile([i - .36, i + .36], (121, 1)), np.c_[z, z], facecolors=dawn(norm(np.c_[z, z])), shade=False, lw=0, rstride=1, cstride=1)
        ax.fill_between(t, i - .36, z, t, i - .36, 0, color=dawn(norm(z.mean())), alpha=.2, lw=0)
        for edge in (-.36, .36):
            ax.plot(t, np.full(121, i + edge), z, color=INK, lw=.5)
        for x, v in zip(year[::4], table[name].iloc[::4]):
            ax.plot([x, x], [i - .36] * 2, [0, v], color=dawn(norm(v)), lw=.7)
    ax.set_yticks(range(len(names)), names, size=7.5, ha="left", va="center")
    ax.set(zlabel="Index", zlim=(0, norm.vmax), box_aspect=(1.5, 1.5, .95))
    ax.view_init(26, -58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.975, .98, .985, 1))
        axis._axinfo["grid"]["color"] = HAIR
    scale_bar(fig, plt.cm.ScalarMappable(norm, dawn), ax, "Index", shrink=.5, location="left")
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
