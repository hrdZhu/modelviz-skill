"""线性规划可行域图

绘制二维线性规划的约束线、可行域、顶点与最优等值线。

数据列（data/data.csv，示例为模拟数据）：name, a, b, limit
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    return pd.DataFrame({"name": ["Machine", "Labour", "Material", "Objective"], "a": [2, 1, 3, 40], "b": [1, 2, 2, 50], "limit": [100, 90, 165, np.nan]})


def draw(data):
    rule, goal = data[data["name"] != "Objective"], data[data["name"] == "Objective"].iloc[0]
    A = np.vstack([rule[["a", "b"]], [[-1, 0], [0, -1]]]).astype(float)
    b = np.r_[rule["limit"], 0, 0]
    corner = []
    for i, j in combinations(range(len(A)), 2):
        if abs(np.linalg.det(A[[i, j]])) > 1e-9:
            p = np.linalg.solve(A[[i, j]], b[[i, j]])
            if (A @ p <= b + 1e-7).all():
                corner.append(p)
    corner = np.unique(np.round(corner, 6), axis=0)
    corner = corner[ConvexHull(corner).vertices]
    c = goal[["a", "b"]].to_numpy(float)
    value = corner @ c
    best = corner[value.argmax()]
    fig, ax = canvas(f"Optimum at x = {best[0]:.0f}, y = {best[1]:.0f}, profit {value.max():,.0f}", "Shaded = feasible region; dashed lines join equal profit; labels give profit at each vertex", (6.8, 5.3))
    span = np.array([corner[:, 0].max(), corner[:, 1].max()]) * 1.35
    x = np.linspace(0, span[0], 200)
    ax.add_patch(Polygon(corner, fc=PALETTE[0], alpha=.16, lw=0))
    for i, row in enumerate(rule.itertuples()):
        y = (row.limit - row.a * x) / row.b
        ax.plot(x, y, color=PALETTE[i + 1], lw=1.9, label=f"{row.name}: {row.a}x + {row.b}y ≤ {row.limit:g}")
    for level in (.5, .75, 1):
        ax.plot(x, (level * value.max() - c[0] * x) / c[1], color=INK, lw=1.4 if level == 1 else .8, ls="--", alpha=1 if level == 1 else .5)
    ax.scatter(*corner.T, s=44, color="white", edgecolor=PALETTE[0], lw=1.8, zorder=3)
    for p, v in zip(corner, value):
        ax.annotate(f"{v:,.0f}", p, (9, 8), textcoords="offset points", size=8.5, weight="bold" if v == value.max() else "normal")
    ax.scatter(*best, marker="*", s=290, color=PALETTE[3], edgecolor="white", zorder=4)
    ax.set(xlim=(0, span[0]), ylim=(0, span[1]), xlabel="Product x", ylabel="Product y")
    ax.legend(loc="upper right")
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
