"""山脊分布图

用山脊图展示多个组别连续变量分布的峰形和位置差异。

数据列（data/data.csv，示例为模拟数据）：group, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def demo_data():
    rng = np.random.default_rng(2)
    rows = [[f"{1960 + 10 * i}s", v] for i in range(7) for v in np.r_[rng.normal(12 + .55 * i, 2.6, 260), rng.normal(18 + .8 * i, 1.8, 90)]]
    return pd.DataFrame(rows, columns=["group", "value"]).round(2)


def draw(data):
    groups = data["group"].unique()
    grid = np.linspace(data["value"].min() - 2, data["value"].max() + 2, 400)
    fig, ax = canvas("Summer temperatures drift warmer each decade", "Kernel density by decade; white line = median; shade follows temperature", (6.6, 5.4))
    dens = {g: stats.gaussian_kde(data.loc[data["group"] == g, "value"])(grid) for g in groups}
    lift = max(d.max() for d in dens.values()) / 1.9
    norm = Normalize(*np.quantile(data["value"], [.02, .98]))
    for i, g in enumerate(groups):
        base, y, z = (len(groups) - 1 - i) * lift, dens[g], 2 * i
        clip = ax.fill_between(grid, base, base + y, color="none", lw=0, zorder=z)
        art = ax.imshow(grid[None], extent=(grid[0], grid[-1], base, base + y.max()), aspect="auto", cmap=DIV.reversed(), norm=norm, zorder=z)
        art.set_clip_path(clip.get_paths()[0], ax.transData)
        ax.plot(grid, base + y, color=INK, lw=1, zorder=z + 1)
        med = data.loc[data["group"] == g, "value"].median()
        ax.plot([med, med], [base, base + np.interp(med, grid, y)], color="white", lw=2, zorder=z + 1)
        ax.text(grid[0], base + lift * .15, g, weight="bold", zorder=20)
        ax.text(grid[-1], base + lift * .15, f"{med:.1f}", ha="right", color=MUTED, zorder=20)
    ax.set(yticks=[], xlabel="Temperature, °C", xlim=(grid[0], grid[-1]), ylim=(0, None))
    ax.spines["left"].set_visible(False)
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
