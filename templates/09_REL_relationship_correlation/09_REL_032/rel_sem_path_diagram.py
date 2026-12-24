"""结构方程路径图

绘制路径模型的标准化系数、显著性与内生变量 R²。

数据列（data/data.csv，示例为模拟数据）：Warming, Rainfall, Soil water, Nutrients, Plant cover, Carbon sink
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(32)
    e = rng.normal(size=(280, 6))
    warm, rain = e[:, 0], -.3 * e[:, 0] + .95 * e[:, 1]
    water = -.35 * warm + .6 * rain + .7 * e[:, 2]
    nutrient = .1 * warm + .35 * water + .85 * e[:, 3]
    cover = .5 * water + .3 * nutrient + .75 * e[:, 4]
    carbon = .05 * warm + .25 * nutrient + .55 * cover + .65 * e[:, 5]
    return pd.DataFrame(np.c_[warm, rain, water, nutrient, cover, carbon], columns=["Warming", "Rainfall", "Soil water", "Nutrients", "Plant cover", "Carbon sink"]).round(4)


def draw(data):
    # edit these two dictionaries to describe another model
    model = {"Soil water": ["Warming", "Rainfall"], "Nutrients": ["Warming", "Soil water"], "Plant cover": ["Soil water", "Nutrients"], "Carbon sink": ["Warming", "Nutrients", "Plant cover"]}
    place = {"Warming": (0, 2), "Rainfall": (0, 0), "Soil water": (2.2, .3), "Nutrients": (3.1, 1.9), "Plant cover": (4.6, .3), "Carbon sink": (6.4, 1.4)}
    Z = pd.DataFrame(stats.zscore(data), columns=data.columns)
    fig, ax = canvas("Rainfall raises the carbon sink through soil water and plant cover", "Standardised path coefficients; width = strength, blue = positive, red = negative, dashed = not significant", (8.8, 4.7))
    for child, parents in model.items():
        X, y = Z[parents].to_numpy(), Z[child].to_numpy()
        inv = np.linalg.inv(X.T @ X)
        b = inv @ X.T @ y
        rss, dof = ((y - X @ b) ** 2).sum(), len(y) - len(parents) - 1
        p = 2 * stats.t.sf(np.abs(b) / np.sqrt(rss / dof * np.diag(inv)), dof)
        for q, coef, pv in zip(parents, b, p):
            sure, start, end = pv < .05, np.array(place[q]), np.array(place[child])
            color = "#A9B4BE" if not sure else PALETTE[0] if coef > 0 else PALETTE[3]
            bend = -.22 if (q, child) == ("Warming", "Carbon sink") else 0
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, shrinkA=40, shrinkB=44, color=color, lw=1 + 7 * abs(coef) if sure else 1.2, ls="-" if sure else "--", connectionstyle=f"arc3,rad={bend}", zorder=1))
            mid = (start + end) / 2 + bend * np.array([-(end - start)[1], (end - start)[0]]) * -.5
            ax.text(*mid, f"{coef:.2f}{stars(pv)}", ha="center", va="center", size=9, weight="bold" if sure else "normal", bbox={"fc": "white", "ec": "none", "pad": 1.5}, zorder=3)
        ax.text(place[child][0], place[child][1] - .42, f"R² = {1 - rss / (y @ y):.2f}", ha="center", size=8.5, color=MUTED)
    for name, (x, y) in place.items():
        inside = name in model
        ax.add_patch(FancyBboxPatch((x - .62, y - .22), 1.24, .44, boxstyle="round,pad=0,rounding_size=.12", fc="#E9F0F6" if inside else "#FBF1E0", ec=PALETTE[0] if inside else PALETTE[1], lw=1.6, zorder=2))
        ax.text(x, y, name, ha="center", va="center", weight="bold", zorder=4)
    ax.set(xlim=(-.8, 7.2), ylim=(-.5, 3), aspect="equal")
    ax.set_axis_off()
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
