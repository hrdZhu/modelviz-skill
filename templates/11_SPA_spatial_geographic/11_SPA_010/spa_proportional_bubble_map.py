"""比例气泡地图

用气泡面积与颜色在空间位置上展示城市规模及增长率。

数据列（data/data.csv，示例为模拟数据）：city, x, y, population, growth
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
from scipy.spatial import ConvexHull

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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(10)
    P = rng.uniform(0, 1, (45, 2)) * [16, 10]
    rank = rng.permutation(45) + 1
    return pd.DataFrame({"city": [f"C{i:02d}" for i in range(1, 46)], "x": P[:, 0], "y": P[:, 1], "population": 900 / rank ** .85, "growth": 2.4 * np.exp(-((P[:, 0] - 13) / 5) ** 2) - .9 + rng.normal(0, .45, 45)}).round(3)


def draw(data):
    data = data.sort_values("population", ascending=False)
    up = data["growth"] > 0
    limit = data["growth"].abs().max()
    fig, ax = canvas(f"Growth concentrates in the east; {(~up).sum()} of {len(data)} cities shrink", "Area = population, colour = annual growth; the ten largest cities are named", (8.4, 5.2))
    hull = data[["x", "y"]].to_numpy()
    turn = np.linspace(0, 2 * np.pi, 40)
    cover = (hull[:, None] + 1.3 * np.c_[np.cos(turn), np.sin(turn)][None]).reshape(-1, 2)
    ax.add_patch(Polygon(cover[ConvexHull(cover).vertices], fc="#F1F4F7", ec="#D5DDE4", lw=1.2, zorder=0))
    area = 2.6 * data["population"]
    dots = ax.scatter(data["x"], data["y"], s=area, c=data["growth"], cmap=DIV, vmin=-limit, vmax=limit, edgecolor="white", lw=1.2, alpha=.92)
    for k, (_, r) in enumerate(data.head(10).iterrows()):
        inside = k < 3
        ax.annotate(r["city"], (r["x"], r["y"]), (0, 0 if inside else np.sqrt(2.6 * r["population"]) / 2 + 6), textcoords="offset points", ha="center", va="center", size=8, weight="bold", color=ink_on(DIV(r["growth"] / limit / 2 + .5)) if inside else INK)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.margins(.02)
    scale_bar(fig, dots, ax, "Annual growth, %")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=np.sqrt(2.6 * v), mfc="none", mec=MUTED, label=f"{v}k") for v in (50, 150, 300)], loc="outside lower center", ncols=3, columnspacing=4, handletextpad=1.8, borderpad=1.2)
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
