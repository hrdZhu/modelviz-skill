"""距离相关与非线性关系图

对比 Pearson 与距离相关系数识别非线性依赖关系。

数据列（data/data.csv，示例为模拟数据）：x, Linear, Quadratic, Sine, Step, Fan, None
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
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


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(27)
    x = rng.uniform(-3, 3, 180)
    e = rng.normal(size=(6, 180))
    return pd.DataFrame({"x": x, "Linear": x + .8 * e[0], "Quadratic": x ** 2 + 1.0 * e[1], "Sine": 2 * np.sin(2 * x) + .5 * e[2], "Step": np.sign(np.abs(x) - 1.6) + .4 * e[3], "Fan": x * e[4], "None": e[5]}).round(4)


def draw(data):
    def dcor(a, b):
        parts = []
        for v in (a, b):
            d = np.abs(np.subtract.outer(v, v))
            parts.append(d - d.mean(0) - d.mean(1)[:, None] + d.mean())
        A, B = parts
        return np.sqrt(max((A * B).mean(), 0) / np.sqrt((A * A).mean() * (B * B).mean()))

    x, names, rng = data["x"].to_numpy(), data.columns[1:], np.random.default_rng(0)
    fig, axes = canvas("Pearson misses curved relations that distance correlation finds", "p-values from 199 permutations of the distance correlation; line = local trend", (8.6, 5.4), nrows=2, ncols=3, sharex=True)
    grid = np.linspace(x.min(), x.max(), 80)
    for ax, name in zip(axes.flat, names):
        y = data[name].to_numpy()
        r, d = stats.pearsonr(x, y)[0], dcor(x, y)
        p = (1 + sum(dcor(x, rng.permutation(y)) >= d for _ in range(199))) / 200
        missed = p < .05 and abs(r) < .2
        color = PALETTE[3] if missed else PALETTE[0] if p < .05 else "#A9B4BE"
        ax.scatter(x, y, s=13, color=color, alpha=.6, lw=0)
        ax.plot(grid, smooth(x, y, grid, .3), color=INK, lw=1.8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        panel(ax, name)
        ax.set_title(f"r = {r:.2f}   dCor = {d:.2f}   p = {p:.3f}", loc="right", size=7.8, color=MUTED)
    fig.legend(handles=[Patch(color=PALETTE[0], label="found by both"), Patch(color=PALETTE[3], label="missed by Pearson"), Patch(color="#A9B4BE", label="independent")], loc="outside lower center", ncols=3)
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
