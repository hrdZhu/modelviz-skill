"""置信椭圆比较图

用嵌套置信椭圆比较二维测量的准确度与精密度。

数据列（data/data.csv，示例为模拟数据）：method, east, north
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(20)
    rows = []
    for name, m, c in (("GPS", (1.1, .6), ((2.2, .9), (.9, 1.4))), ("RTK", (.1, -.1), ((.12, .02), (.02, .1))), ("Wi-Fi", (-1.6, 1.4), ((3, -1.6), (-1.6, 3)))):
        rows += [[name, *p] for p in rng.multivariate_normal(m, c, 80)]
    return pd.DataFrame(rows, columns=["method", "east", "north"]).round(3)


def draw(data):
    names = data["method"].unique()
    limit = np.abs(data[["east", "north"]].to_numpy()).max() * 1.05
    fig, axes = canvas("RTK is both accurate and precise", "Position error, m; shading = 50 and 95% ellipses; arrow = bias of the mean", (8.8, 3.9), ncols=len(names), sharex=True, sharey=True)
    turn = np.linspace(0, 2 * np.pi, 120)
    for i, (ax, name) in enumerate(zip(axes, names)):
        xy = data.loc[data["method"] == name, ["east", "north"]].to_numpy()
        value, vector = np.linalg.eigh(np.cov(xy.T))
        for level in (.95, .5):
            ring = vector @ (np.sqrt(value * stats.chi2.ppf(level, 2))[:, None] * np.array([np.cos(turn), np.sin(turn)])) + xy.mean(0)[:, None]
            ax.fill(*ring, color=PALETTE[i], alpha=.2, lw=0)
            ax.plot(*ring, color=PALETTE[i], lw=1.1)
        ax.scatter(*xy.T, s=9, color=PALETTE[i], alpha=.6, lw=0)
        ax.axhline(0, color=MUTED, lw=.8, zorder=0)
        ax.axvline(0, color=MUTED, lw=.8, zorder=0)
        ax.annotate("", xy.mean(0), (0, 0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
        ax.set(aspect="equal", xlim=(-limit, limit), ylim=(-limit, limit), xlabel="East error, m")
        panel(ax, f"{name}  RMSE {np.sqrt((xy ** 2).sum(1).mean()):.2f} m")
    axes[0].set_ylabel("North error, m")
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
