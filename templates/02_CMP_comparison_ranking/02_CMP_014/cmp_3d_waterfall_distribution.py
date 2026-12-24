"""三维瀑布图

用三维瀑布图展示多组分布曲线在连续维度上的层叠变化。

数据列（data/data.csv，示例为模拟数据）：wavelength, 0 mg, 5 mg, 10 mg, 20 mg, 40 mg, 60 mg, 80 mg, 100 mg
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    x = np.linspace(400, 800, 161)
    frame = {"wavelength": x}
    for i, dose in enumerate([0, 5, 10, 20, 40, 60, 80, 100]):
        frame[f"{dose} mg"] = (.3 + .09 * i) * np.exp(-((x - 520 - 9 * i) / 34) ** 2) + .25 * np.exp(-((x - 660) / 26) ** 2)
    return pd.DataFrame(frame).round(5)


def draw(data):
    x, series = data.iloc[:, 0].to_numpy(), data.columns[1:]
    fig, ax = canvas("Emission peak shifts and grows with dose", "Stacked spectra; front curve = lowest dose", (7, 5.6),
                     subplot_kw={"projection": "3d"})
    shades = SEQ(np.linspace(.25, 1, len(series)))
    for i in reversed(range(len(series))):
        y = data[series[i]].to_numpy()
        ax.fill_between(x, i, y, x, i, 0, color=shades[i], alpha=.55)
        ax.plot(x, i, y, color=shades[i], lw=1.5)
        ax.scatter(x[y.argmax()], i, y.max(), color=PALETTE[3], s=16, depthshade=False)
    ax.set(yticks=range(len(series)), xlabel="Wavelength, nm", zlabel="Intensity", box_aspect=(1.5, 1.4, .8))
    ax.set_yticklabels(series, size=7.5, ha="left", va="center")
    ax.view_init(27, -66)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = HAIR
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
