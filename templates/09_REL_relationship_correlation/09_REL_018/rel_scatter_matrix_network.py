"""散点矩阵与相关性网络图

用散点矩阵和相关性网络组合展示多变量关系、密度和路径连接。

数据列（data/data.csv，示例为模拟数据）：Drought, Heat, Fuel, Humidity, Fire
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


def demo_data():
    rng = np.random.default_rng(18)
    a, b = rng.normal(size=(2, 260))
    X = np.c_[a, .8 * a + .6 * rng.normal(size=260), b, -.7 * b + .4 * a + .6 * rng.normal(size=260), .5 * a + .5 * b + .7 * rng.normal(size=260)]
    return pd.DataFrame(X, columns=["Drought", "Heat", "Fuel", "Humidity", "Fire"]).round(4)


def draw(data):
    names, n = data.columns, data.shape[1]
    precision = np.linalg.inv(data.corr())
    partial = -precision / np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
    fig = plt.figure(figsize=(11, 6), layout="constrained")
    fig.get_layout_engine().set(rect=(.01, .01, .98, .88), w_pad=.05, h_pad=.05)
    fig.text(.015, .975, "Direct links are fewer than raw correlations suggest", size=13, weight="bold", va="top")
    fig.text(.015, .93, "Left: joint density and histogram; right: network of partial correlations with |r| > 0.15", size=8.8, color=MUTED, va="top")
    left, right = fig.subfigures(1, 2, width_ratios=[1.35, 1])
    axes = left.subplots(n, n, sharex="col")
    for i in range(n):
        for j in range(n):
            ax, x, y = axes[i, j], data[names[j]], data[names[i]]
            if i == j:
                ax.hist(x, 18, color=PALETTE[i], alpha=.85, rwidth=.92)
                ax.set_yticks([])
            elif i > j:
                z = stats.gaussian_kde([x, y])
                gx, gy = np.mgrid[x.min():x.max():45j, y.min():y.max():45j]
                ax.scatter(x, y, s=4, color="#B9C5CF", lw=0)
                ax.contour(gx, gy, z([gx.ravel(), gy.ravel()]).reshape(gx.shape), 4, cmap=SEQ, linewidths=1)
            else:
                r = stats.pearsonr(x, y)[0]
                ax.text(.5, .5, f"{r:.2f}", transform=ax.transAxes, ha="center", va="center", size=8 + 8 * abs(r), color=DIV(.5 + .5 * np.sign(r) * max(abs(r), .6)), weight="bold")
                ax.set_axis_off()
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            if i == n - 1:
                ax.set_xlabel(names[j])
            if j == 0:
                ax.set_ylabel(names[i])
    net = right.subplots()
    angle = np.pi / 2 + 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(angle), np.sin(angle)]
    for i, j in combinations(range(n), 2):
        r = partial[i, j]
        if abs(r) > .15:
            net.plot(*pos[[i, j]].T, color=PALETTE[0] if r > 0 else PALETTE[3], lw=14 * abs(r), alpha=.75, solid_capstyle="round", zorder=1)
            net.text(*(pos[i] * .55 + pos[j] * .45), f"{r:.2f}", ha="center", va="center", size=8.5, zorder=4, bbox={"fc": "white", "ec": "none", "pad": 1.2})
    net.scatter(*pos.T, s=1700, color=PALETTE[:n], edgecolor="white", lw=2, zorder=3)
    for (x, y), name in zip(pos, names):
        net.text(x * 1.42, y * 1.32, name, ha="center", va="center", weight="bold")
    net.set(xlim=(-1.8, 1.8), ylim=(-1.6, 1.6), aspect="equal")
    net.set_axis_off()
    net.legend(handles=[Line2D([], [], color=PALETTE[0], lw=4, label="positive"), Line2D([], [], color=PALETTE[3], lw=4, label="negative")], loc="lower center", ncols=2)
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
