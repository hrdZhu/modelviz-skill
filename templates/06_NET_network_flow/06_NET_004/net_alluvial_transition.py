"""冲积类别转移图

用跨期流带展示类别成员在多个时点间的转移。

数据列（data/data.csv，示例为模拟数据）：2000, 2010, 2020
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle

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


def ribbon(ax, x0, x1, low0, high0, low1, high1, color, alpha=0.45):
    """Smooth horizontal band joining two vertical intervals."""
    t = np.linspace(0, 1, 50)
    s = t * t * (3 - 2 * t)
    ax.fill_between(x0 + (x1 - x0) * t, low0 + (low1 - low0) * s, high0 + (high1 - high0) * s,
                    color=color, alpha=alpha, lw=0)


def demo_data():
    rng = np.random.default_rng(4)
    kinds = ["Forest", "Cropland", "Grassland", "Urban"]
    P = np.array([[.82, .1, .05, .03], [.05, .76, .05, .14], [.08, .18, .66, .08], [0, 0, 0, 1.]])
    now = rng.choice(4, 600, p=[.36, .34, .22, .08])
    frame = {}
    for year in (2000, 2010, 2020):
        frame[str(year)] = [kinds[k] for k in now]
        now = np.array([rng.choice(4, p=P[k]) for k in now])
    return pd.DataFrame(frame)


def draw(data):
    stages = list(data.columns)
    kinds = data[stages[0]].value_counts().index.tolist()
    kinds += [k for s in stages[1:] for k in data[s].unique() if k not in kinds]
    n, gap, w = len(data), len(data) * .03, .07
    top = {}
    for s in stages:
        y = 0
        for k in kinds:
            c = int((data[s] == k).sum())
            top[s, k] = (y, c)
            y -= c + gap
    grow = {k: top[stages[-1], k][1] / max(top[stages[0], k][1], 1) - 1 for k in kinds}
    winner = max(grow, key=grow.get)
    fig, ax = canvas(f"{winner} area grows {grow[winner]:.0%}", f"Class of {n} sample plots at each survey; bands follow the same plots", (7.6, 4.9))
    for i, (a, b) in enumerate(zip(stages, stages[1:])):
        flow = data.groupby([a, b]).size()
        left, right = {k: top[a, k][0] for k in kinds}, {k: top[b, k][0] for k in kinds}
        for p in kinds:
            for q in kinds:
                v = flow.get((p, q), 0)
                if v:
                    stay = p == q
                    ribbon(ax, i + w, i + 1 - w, left[p] - v, left[p], right[q] - v, right[q], PALETTE[[2, 1, 5, 3][kinds.index(p) % 4]], .22 if stay else .6)
                    left[p] -= v
                    right[q] -= v
    for i, s in enumerate(stages):
        for j, k in enumerate(kinds):
            y, c = top[s, k]
            ax.add_patch(Rectangle((i - w, y - c), 2 * w, c, fc=PALETTE[[2, 1, 5, 3][j % 4]], lw=0))
            ax.text(i, y - c / 2, f"{c / n:.0%}", ha="center", va="center", color=INK if j == 1 else "white", size=8.5)
            if i in (0, len(stages) - 1):
                ax.text(i + (-.1 if i == 0 else .1), y - c / 2, k, ha="right" if i == 0 else "left", va="center", weight="bold")
        ax.text(i, gap * .8, s, ha="center", weight="bold", size=11)
    ax.set(xlim=(-.4, len(stages) - .6), ylim=(-n - gap * len(kinds), gap * 2.5))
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
