"""马尔可夫转移图

用状态节点、转移概率箭头和稳态分布展示马尔可夫链。

数据列（data/data.csv，示例为模拟数据）：Healthy, At risk, Ill, Recovered, state
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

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
    names = ["Healthy", "At risk", "Ill", "Recovered"]
    return pd.DataFrame([[.86, .12, .02, 0], [.2, .55, .25, 0], [0, .05, .5, .45], [.3, .1, 0, .6]], columns=names).assign(state=names)


def draw(data):
    names = data["state"].tolist()
    P = data[names].to_numpy(float)
    n = len(P)
    value, vector = np.linalg.eig(P.T)
    steady = np.abs(vector[:, np.abs(value - 1).argmin()].real)
    steady /= steady.sum()
    fig, (ax, bars) = canvas(f"In the long run {steady.max():.0%} of people are {names[steady.argmax()].lower()}", "Arrow width = transition probability; inner number = probability of staying", (8.4, 4.9), ncols=2, width_ratios=[2, 1])
    turn = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    xy = np.c_[np.cos(turn) * 1.25, np.sin(turn)]
    for i, j in np.ndindex(n, n):
        if i != j and P[i, j] > 0:
            ax.add_patch(FancyArrowPatch(xy[i], xy[j], connectionstyle="arc3,rad=.18", arrowstyle="-|>", mutation_scale=9 + 14 * P[i, j], shrinkA=33, shrinkB=33, lw=.8 + 9 * P[i, j], color=PALETTE[i], alpha=.6))
            mid, step = (xy[i] + xy[j]) / 2, xy[j] - xy[i]
            spot = mid + np.array([step[1], -step[0]]) * .13
            ax.text(*spot, f"{P[i, j]:.2f}", ha="center", va="center", size=8.5, bbox={"fc": "white", "ec": "none", "pad": 1, "alpha": .85})
    for i, (x, y) in enumerate(xy):
        ax.scatter(x, y, s=2900, color=PALETTE[i], edgecolor="white", lw=2, zorder=3)
        ax.text(x, y, f"{names[i]}\n{P[i, i]:.2f}", ha="center", va="center", color=INK if i == 1 else "white", weight="bold", size=8.8, zorder=4)
    ax.set(xlim=(-1.75, 1.75), ylim=(-1.42, 1.42), aspect="equal")
    ax.axis("off")
    share, path = np.eye(n)[0], []
    for _ in range(25):
        path.append(share)
        share = share @ P
    path = np.array(path)
    for i, name in enumerate(names):
        bars.plot(path[:, i], color=PALETTE[i])
        bars.text(24.6, steady[i], f"{steady[i]:.0%}", va="center", weight="bold", size=8.5)
    bars.set(xlabel="Step", ylabel="Share of population", ylim=(0, 1), xlim=(0, 24))
    panel(bars, "Convergence to steady state")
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
