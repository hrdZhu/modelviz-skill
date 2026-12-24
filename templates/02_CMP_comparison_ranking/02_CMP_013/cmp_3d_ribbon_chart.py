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


def demo_data():
    rng = np.random.default_rng(13)
    years = np.arange(2010, 2025)
    rows = [[y, s, 20 + 8 * i + 6 * np.sin((y - 2010) / 2.5 + i) + 1.5 * i * (y - 2010) / 3 + rng.normal(0, .8)]
            for i, s in enumerate(["Hainan", "Yunnan", "Hubei", "Shanxi", "Jilin"]) for y in years]
    return pd.DataFrame(rows, columns=["year", "series", "value"]).round(2)


def draw(data):
    fig, ax = canvas("Five provinces, one rising front", "Ribbon height = index value; depth separates provinces",
                     (7, 5.6), subplot_kw={"projection": "3d"})
    names = data["series"].unique()
    for i, name in reversed(list(enumerate(names))):
        part = data[data["series"] == name]
        t = np.linspace(part["year"].min(), part["year"].max(), 90)
        z = PchipInterpolator(part["year"], part["value"])(t)
        ax.plot_surface(np.c_[t, t], np.tile([i - .24, i + .24], (90, 1)), np.c_[z, z], color=PALETTE[i], shade=True,
                        lw=0, rstride=1, cstride=1)
        ax.plot(t, np.full(90, i - .24), z, color="white", lw=.7)
        ax.text(t[-1] + .6, i, z[-1], name, size=8.5, weight="bold")
    ax.set(yticks=range(len(names)), yticklabels=[], zlabel="Index", box_aspect=(1.7, 1.2, .8))
    ax.view_init(24, -62)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.965, .975, .985, 1))
        axis._axinfo["grid"]["color"] = "white"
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
