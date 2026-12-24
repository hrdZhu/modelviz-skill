"""三目标帕累托曲面图

用三维散点和投影展示三目标优化的帕累托曲面。

数据列（data/data.csv，示例为模拟数据）：cost, time, risk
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(3)
    v = np.abs(rng.normal(size=(240, 3)))
    return pd.DataFrame(v / np.linalg.norm(v, axis=1, keepdims=True) * (1 + rng.gamma(1, .035, (240, 1))), columns=["cost", "time", "risk"]).round(4)


def draw(data):
    F = data.to_numpy(float)
    beaten = np.array([((F <= f).all(1) & (F < f).any(1)).any() for f in F])
    front = F[~beaten]
    unit = (front - front.min(0)) / np.ptp(front, 0)
    far = unit.max(1)
    best = front[far.argmin()]
    fig, ax = canvas("The balanced plan sits mid-surface", f"{len(front)} non-dominated solutions; colour = worst normalised objective; dots on the walls are projections", (6.8, 5.8), subplot_kw={"projection": "3d"})
    top = F.max(0) * 1.08
    for axis, wall in ((0, 0), (1, top[1]), (2, 0)):
        shadow = front.copy()
        shadow[:, axis] = wall
        ax.scatter(*shadow.T, s=5, color="#CBD4DC", depthshade=False, lw=0)
    dots = ax.scatter(*front.T, c=far, cmap=SEQ.reversed(), s=34, edgecolor="white", lw=.4, depthshade=False)
    ax.scatter(*best, marker="*", s=320, color=PALETTE[1], edgecolor=INK, depthshade=False)
    for axis, wall in ((0, 0), (1, top[1]), (2, 0)):
        foot = best.copy()
        foot[axis] = wall
        ax.plot(*np.array([best, foot]).T, color=PALETTE[1], lw=1, ls="--")
    ax.set(xlabel=data.columns[0].capitalize(), ylabel=data.columns[1].capitalize(), zlabel=data.columns[2].capitalize(), xlim=(0, top[0]), ylim=(0, top[1]), zlim=(0, top[2]))
    ax.view_init(24, -48)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.97, .98, .99, 1))
        axis._axinfo["grid"]["color"] = "white"
    scale_bar(fig, dots, ax, "Worst objective, scaled", shrink=.5, pad=.08)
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
