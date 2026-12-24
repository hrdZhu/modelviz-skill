"""三元图

用三元散点图展示三个组成部分之和固定时的比例结构与分布。

数据列（data/data.csv，示例为模拟数据）：group, sand, silt, clay, carbon
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy import stats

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
    rng = np.random.default_rng(2)
    rows = []
    for name, mean in {"Topsoil": (9, 6, 4), "Subsoil": (4, 8, 7), "Sediment": (3, 11, 3), "Loess": (6, 3, 9)}.items():
        parts = rng.dirichlet(np.array(mean) * 1.3, 95) * 100
        rows += [[name, *p, 6 + .35 * p[2] + .1 * p[1] + rng.normal(0, 3)] for p in parts]
    return pd.DataFrame(rows, columns=["group", "sand", "silt", "clay", "carbon"]).round(2)


def draw(data):
    corner = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]])
    share = data[["sand", "silt", "clay"]].to_numpy()
    xy = share / share.sum(1, keepdims=True) @ corner
    groups = list(data["group"].unique())
    richest = data.groupby("group")["carbon"].mean().idxmax()
    fig, ax = canvas(f"{richest} holds the most carbon", "Ternary composition; colour and area = organic carbon, contours = sample density, marker shape = layer", (8.2, 7))
    wine = LinearSegmentedColormap.from_list("wine", ["#FCE7B2", "#F3A65A", "#D44D5C", "#7A2566", "#2A1A4A"])
    outline = Polygon(corner, fc="#FAFBFC", ec=INK, lw=1.5, zorder=0)
    ax.add_patch(outline)
    for t in np.arange(.1, 1, .1):
        for k, c in enumerate(("#3E7CB9", "#2A9D74", "#C2456B")):
            a, b, o = corner[k], corner[(k + 1) % 3], corner[(k + 2) % 3]
            start, end = t * a + (1 - t) * b, t * a + (1 - t) * o
            ax.plot(*np.c_[start, end], color=c, lw=.6, ls=(0, (5, 3)), alpha=.6, zorder=1)
            out = start + (b - o) / np.linalg.norm(b - o) * .035
            ax.text(*out, f"{t * 100:.0f}", size=7.5, color=c, ha="center", va="center")
    gx, gy = np.meshgrid(np.linspace(0, 1, 140), np.linspace(0, .87, 140))
    z = stats.gaussian_kde(xy.T, .22)([gx.ravel(), gy.ravel()]).reshape(gx.shape)
    for art in (ax.contourf(gx, gy, z, 8, cmap="Greys", alpha=.28, zorder=1), ax.contour(gx, gy, z, 8, colors="#5A6673", linewidths=.5, zorder=2)):
        art.set_clip_path(outline)
    carbon = data["carbon"]
    size = 8 + 85 * ((carbon - carbon.min()) / np.ptp(carbon)) ** 1.5
    for g, m in zip(groups, "osD^"):
        k = (data["group"] == g).to_numpy()
        dots = ax.scatter(*xy[k].T, s=size[k], c=carbon[k], cmap=wine, vmin=carbon.min(), vmax=carbon.max(), marker=m, edgecolor="white", lw=.45, zorder=3)
        ax.scatter(*xy[k].mean(0), s=190, marker=m, color="white", edgecolor=INK, lw=1.8, zorder=5)
    for point, name, shift, turn, c in ((corner[[0, 1]].mean(0), "Silt, %  →", (0, -.085), 0, "#2A9D74"), (corner[[1, 2]].mean(0), "←  Clay, %", (.085, .05), -60, "#C2456B"), (corner[[0, 2]].mean(0), "←  Sand, %", (-.085, .05), 60, "#3E7CB9")):
        ax.text(*(point + shift), name, rotation=turn, ha="center", va="center", weight="bold", color=c, size=10.5)
    ax.set(xlim=(-.06, 1.06), ylim=(-.12, .92), aspect="equal")
    ax.axis("off")
    first = ax.legend(handles=[Line2D([], [], marker=m, ls="", color="white", mec=INK, ms=7, label=g) for g, m in zip(groups, "osD^")], title="Group mean", loc="upper left", bbox_to_anchor=(-.02, 1))
    ax.add_artist(first)
    ticks = np.quantile(carbon, [.1, .5, .9]).round()
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#D44D5C", mec="white", ms=np.sqrt(8 + 85 * ((v - carbon.min()) / np.ptp(carbon)) ** 1.5), label=f"{v:.0f}") for v in ticks], title="Carbon, g/kg", loc="upper right", bbox_to_anchor=(1.02, 1))
    scale_bar(fig, dots, ax, "Organic carbon, g/kg", shrink=.75)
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
