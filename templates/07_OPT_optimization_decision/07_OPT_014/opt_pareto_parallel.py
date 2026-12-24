"""多目标解平行坐标图

用平行坐标比较帕累托解集在多个目标上的取舍。

数据列（data/data.csv，示例为模拟数据）：Cost, Emission, Delay, Risk
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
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


def demo_data():
    rng = np.random.default_rng(14)
    w = rng.dirichlet((1.1, 1.1, 1.1, 1.1), 70)
    return pd.DataFrame({"Cost": 80 + 220 * (1 - w[:, 0]) ** 2, "Emission": 10 + 90 * (1 - w[:, 1]) ** 2, "Delay": 2 + 16 * (1 - w[:, 2]) ** 2, "Risk": 100 * (1 - w[:, 3]) ** 2}).round(2)


def draw(data):
    unit = (data - data.min()) / (data.max() - data.min())  # every objective is minimised
    role = {"Balanced": unit.max(axis=1).idxmin()} | {f"Lowest {c.lower()}": data[c].idxmin() for c in data.columns[:2]}
    fig, ax = canvas("No plan wins on every objective", f"{len(data)} Pareto-optimal plans, scaled so that lower is better; three archetypes highlighted", (7.8, 4.6))
    x = np.arange(data.shape[1])
    ax.add_collection(LineCollection([np.c_[x, row] for row in unit.to_numpy()], color="#A9BACA", lw=.8, alpha=.55))
    for j, name in enumerate(data):
        ax.add_patch(Rectangle((j - .025, 0), .05, 1, fc="#E8EDF1", lw=0))
        ax.text(j, 1.045, f"{data[name].max():.0f}", ha="center", size=8, color=MUTED)
        ax.text(j, -.075, f"{data[name].min():.0f}\n{name}", ha="center", va="top", size=9, linespacing=1.5, weight="bold")
    for k, (name, i) in enumerate(role.items()):
        ax.plot(x, unit.loc[i], color=PALETTE[[3, 0, 2][k]], lw=3, marker="o", ms=9, mec="white", label=name)
        for j in x:
            ax.annotate(f"{data.iloc[i, j]:.0f}", (j, unit.iloc[i, j]), (10, 0), textcoords="offset points", va="center", size=8, bbox={"fc": "white", "ec": "none", "pad": .6, "alpha": .8})
    ax.set(xlim=(-.25, x[-1] + .3), ylim=(-.2, 1.12))
    ax.axis("off")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, .99))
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
