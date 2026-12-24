"""关系和弦图

用和弦图展示实体、类别或物种之间的成对关系和连接强度。

数据列（data/data.csv，示例为模拟数据）：source, target, flow
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Polygon, Wedge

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


def demo_data():
    rng = np.random.default_rng(1)
    names = ["Beijing", "Shanghai", "Guangzhou", "Chengdu", "Wuhan", "Xi'an", "Harbin"]
    pull = np.array([9, 10, 8, 6, 5, 4, 2])
    return pd.DataFrame([[a, b, int(rng.gamma(3, pull[i] * pull[j] / 12))] for i, a in enumerate(names) for j, b in enumerate(names) if i != j], columns=["source", "target", "flow"])


def draw(data):
    names = pd.unique(data[["source", "target"]].to_numpy().ravel())
    M = data.pivot_table(index="source", columns="target", values="flow", aggfunc="sum").reindex(index=names, columns=names).fillna(0).to_numpy()
    total = M.sum(0) + M.sum(1)
    gap = np.radians(3)
    unit = (2 * np.pi - gap * len(names)) / total.sum()
    begin = np.pi / 2 - np.r_[0, np.cumsum(total * unit + gap)[:-1]]
    fig, ax = canvas(f"{names[total.argmax()]} anchors the travel network", "Ribbon width = trips; colour follows the origin with the larger flow; label = total trips", (6.8, 6.9))
    cursor, slot = begin.copy(), {}
    for i in range(len(names)):
        for j in np.roll(np.arange(len(names)), -i)[::-1]:
            if i != j:
                size = (M[i, j] + M[j, i]) * unit
                slot[i, j] = (cursor[i], cursor[i] - size)
                cursor[i] -= size

    def arc(a, b, r=1.0):
        t = np.linspace(a, b, 24)
        return np.c_[r * np.cos(t), r * np.sin(t)]

    def bridge(p, q):
        t = np.linspace(0, 1, 40)[:, None]
        return (1 - t) ** 2 * p + t ** 2 * q  # quadratic Bezier through the centre

    for i, j in sorted(combinations(range(len(names)), 2), key=lambda e: -(M[e] + M[e[::-1]])):
        a, b = arc(*slot[i, j], .97), arc(*slot[j, i], .97)
        shape = np.vstack([a, bridge(a[-1], b[0]), b, bridge(b[-1], a[0])])
        ax.add_patch(Polygon(shape, fc=PALETTE[i if M[i, j] >= M[j, i] else j], alpha=.42, ec="white", lw=.5))
    for i, name in enumerate(names):
        stop = begin[i] - total[i] * unit
        ax.add_patch(Wedge((0, 0), 1.07, np.degrees(stop), np.degrees(begin[i]), width=.08, fc=PALETTE[i], lw=0))
        mid = (begin[i] + stop) / 2
        ax.text(1.13 * np.cos(mid), 1.13 * np.sin(mid), f"{name}\n{total[i]:,.0f}", ha="left" if np.cos(mid) > .15 else "right" if np.cos(mid) < -.15 else "center", va="center", weight="bold", size=9)
    ax.set(xlim=(-1.45, 1.45), ylim=(-1.25, 1.25), aspect="equal")
    ax.axis("off")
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
