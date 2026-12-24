"""相关性网络与雷达报告

用相关性网络、矩阵和雷达图组合展示变量关系与综合指标轮廓。

数据列（data/data.csv，示例为模拟数据）：Growth, Innovation, Equity, Green, Openness, Sharing, Safety, region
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(21)
    names, out = ["Growth", "Innovation", "Equity", "Green", "Openness", "Sharing", "Safety"], []
    for g, m in (("East", [78, 80, 62, 60, 82, 66, 70]), ("Central", [64, 58, 60, 62, 52, 60, 72]), ("West", [50, 44, 55, 75, 40, 52, 66])):
        f = rng.normal(size=(40, 2))
        out.append(pd.DataFrame(m + 6 * f @ np.array([[1, 1, 0, -.6, .9, .3, .1], [0, .2, 1, .4, 0, 1, .7]]) + rng.normal(0, 4, (40, 7)), columns=names).assign(region=g))
    return pd.concat(out).round(2)


def draw(data):
    names, groups = [c for c in data if c != "region"], data["region"].unique()
    n, cut = len(names), .4
    inner = data[names] - data.groupby("region")[names].transform("mean")
    R = inner.corr().to_numpy()
    fig = plt.figure(figsize=(11.4, 4.6), layout="constrained")
    fig.get_layout_engine().set(rect=(.01, .01, .98, .84), w_pad=.05)
    fig.text(.015, .965, "Regions differ in profile, yet the indicators are linked in the same way", size=13, weight="bold", va="top")
    fig.text(.015, .905, f"Network and matrix use within-region correlation (links |r| ≥ {cut}); radar shows regional means", size=8.8, color=MUTED, va="top")
    net, mat, radar = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133, projection="polar")
    angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(angle), np.sin(angle)]
    for i, j in combinations(range(n), 2):
        if abs(R[i, j]) >= cut:
            net.plot(*pos[[i, j]].T, color=DIV((R[i, j] + 1) / 2), lw=8 * abs(R[i, j]), zorder=1)
    net.scatter(*pos.T, s=180 + 150 * ((np.abs(R) >= cut).sum(0) - 1), color="#40566B", edgecolor="white", lw=1.5, zorder=2)
    for p, name in zip(pos, names):
        net.text(*(p * 1.33), name, ha="center", va="center", weight="bold", size=8.5)
    net.set(xlim=(-1.6, 1.6), ylim=(-1.5, 1.5), aspect="equal")
    net.set_axis_off()
    image = mat.imshow(np.where(np.tri(n, k=-1), R, np.nan), cmap=DIV, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i):
            mat.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", size=8, color=ink_on(DIV((R[i, j] + 1) / 2)))
    mat.set(xticks=range(n - 1), yticks=range(1, n), xticklabels=names[:-1], yticklabels=names[1:], ylim=(n - .5, .5), xlim=(-.5, n - 1.5))
    mat.tick_params(axis="x", rotation=45, labelcolor=INK)
    mat.tick_params(axis="y", labelcolor=INK)
    bare(mat)
    scale_bar(fig, image, mat, "Pearson r", shrink=.6)
    turn = 2 * np.pi * np.arange(n + 1) / n
    radar.set(theta_offset=np.pi / 2, theta_direction=-1, ylim=(20, 95), yticks=[40, 60, 80])
    radar.set_yticklabels(["40", "60", "80"], size=7)
    for k, g in enumerate(groups):
        v = data[data["region"] == g][names].mean().to_numpy()
        radar.plot(turn, np.r_[v, v[0]], color=PALETTE[k], marker="o", ms=4, label=g)
        radar.fill(turn, np.r_[v, v[0]], color=PALETTE[k], alpha=.08)
    radar.set_xticks(turn[:-1], names)
    radar.tick_params(axis="x", labelcolor=INK, pad=6)
    radar.spines["polar"].set_visible(False)
    radar.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3)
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
