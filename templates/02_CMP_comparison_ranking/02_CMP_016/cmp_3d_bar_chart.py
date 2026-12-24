"""3D柱状图

用三维柱状图展示二维类别网格上的数值高度差异。

数据列（data/data.csv，示例为模拟数据）：load, speed, output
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


def demo_data():
    x, y = np.meshgrid(np.arange(8), np.arange(6))
    z = 20 + 60 * np.exp(-((x - 5) ** 2 + (y - 3.2) ** 2) / 6) + 18 * np.exp(-((x - 1) ** 2 + (y - 1) ** 2) / 3)
    return pd.DataFrame({"load": x.ravel() * 10 + 10, "speed": y.ravel() * 5 + 5, "output": z.ravel().round(2)})


def draw(data):
    grid = data.pivot(index="speed", columns="load", values="output")
    n, m = grid.shape
    gx, gy = np.meshgrid(np.arange(m), np.arange(n))
    z = grid.to_numpy()
    best = np.unravel_index(z.argmax(), z.shape)
    color = SEQ((z - z.min()) / np.ptp(z) * .85 + .05)
    color[best] = matplotlib.colors.to_rgba(PALETTE[1])
    fig, ax = canvas(f"Output peaks at load {grid.columns[best[1]]}, speed {grid.index[best[0]]}",
                     "Response over the two-factor grid; the optimum is highlighted", (6.8, 5.6), subplot_kw={"projection": "3d"})
    ax.bar3d(gx.ravel() - .36, gy.ravel() - .36, 0, .72, .72, z.ravel(), color=color.reshape(-1, 4), shade=True)
    ax.text(best[1], best[0], z.max() + 5, f"{z.max():.0f}", ha="center", weight="bold")
    ax.set(xlabel="Load", ylabel="Speed", zlabel="Output", box_aspect=(1.3, 1, .75))
    ax.set_xticks(range(m), grid.columns)
    ax.set_yticks(range(n), grid.index)
    ax.view_init(30, -120)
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
