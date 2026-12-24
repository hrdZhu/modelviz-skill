"""决策树收益图

用决策节点、机会节点和期望收益展示风险决策过程。

数据列（data/data.csv，示例为模拟数据）：option, state, probability, payoff
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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
    rows = [("Large plant", "High demand", .55, 180), ("Large plant", "Medium demand", .25, 60), ("Large plant", "Low demand", .20, -90), ("Small plant", "High demand", .55, 80),
            ("Small plant", "Medium demand", .25, 55), ("Small plant", "Low demand", .20, 25), ("Outsource", "High demand", .55, 50), ("Outsource", "Medium demand", .25, 35), ("Outsource", "Low demand", .20, 10)]
    return pd.DataFrame(rows, columns=["option", "state", "probability", "payoff"])


def draw(data):
    expected = (data["probability"] * data["payoff"]).groupby(data["option"], sort=False).sum()
    best = expected.idxmax()
    leaf = -np.arange(len(data), dtype=float) - pd.factorize(data["option"])[0] * .5
    middle = pd.Series(leaf).groupby(data["option"], sort=False).mean()
    fig, ax = canvas(f"Choose {best.lower()}: expected payoff {expected[best]:.0f}", "Square = decision, circle = chance; the highlighted branch maximises expected value", (8.4, 5.4))
    root = middle.mean()
    limit = data["payoff"].abs().max()
    for name, y in middle.items():
        hot = name == best
        color = PALETTE[1] if hot else "#AFBBC6"
        ax.plot([0, .5, 1.4], [root, y, y], color=color, lw=4 if hot else 1.8, zorder=1)
        ax.text(.95, y + .17, name, ha="center", weight="bold" if hot else "normal")
        ax.scatter(1.4, y, s=1050, color=PALETTE[0] if hot else "#8FA3B5", edgecolor="white", lw=2, zorder=3)
        ax.text(1.4, y, f"{expected[name]:.0f}", ha="center", va="center", color="white", weight="bold", zorder=4)
    for y, row in zip(leaf, data.itertuples()):
        hot = row.option == best
        ax.plot([1.4, 1.9, 2.75], [middle[row.option], y, y], color=PALETTE[0] if hot else "#C3CDD6", lw=.8 + 5 * row.probability, zorder=1, solid_joinstyle="round")
        ax.text(2.3, y + .15, f"{row.state} ({row.probability:.0%})", ha="center", size=8.5)
        ax.barh(y, row.payoff / limit * .5, left=3.35, height=.5, color=PALETTE[2] if row.payoff > 0 else PALETTE[3])
        ax.text(3.35 + row.payoff / limit * .5 + (.04 if row.payoff > 0 else -.04), y, f"{row.payoff:+d}", ha="left" if row.payoff > 0 else "right", va="center", weight="bold")
    ax.scatter(0, root, marker="s", s=620, color=INK, zorder=3)
    ax.set(xlim=(-.15, 4.05), ylim=(leaf.min() - .6, .7))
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
