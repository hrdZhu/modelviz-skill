"""极坐标扇区评分图

用扇区半径展示分层指标得分，并在外圈标注一级维度均值。

数据列（data/data.csv，示例为模拟数据）：dimension, indicator, score
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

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


def wedge_text(ax, angle, radius, text, **style):
    """Label on a polar axis, rotated to stay readable (angle in radians, zero at the right)."""
    degree = np.degrees(angle) % 360
    flip = 90 < degree < 270
    ax.text(angle, radius, text, rotation=degree + 180 * flip, rotation_mode="anchor",
            ha="right" if flip else "left", va="center", **style)


def demo_data():
    rng = np.random.default_rng(17)
    tree = {"Economy": ["Growth", "Jobs", "Trade", "Income"], "Society": ["Health", "School", "Housing"], "Ecology": ["Air", "Water", "Forest", "Waste"], "Governance": ["Law", "Data", "Trust"]}
    return pd.DataFrame([[d, i, rng.uniform(35, 97)] for d, items in tree.items() for i in items], columns=["dimension", "indicator", "score"]).round(1)


def draw(data):
    n, mean = len(data), data.groupby("dimension", sort=False)["score"].mean()
    width = 2 * np.pi / n
    angle = np.pi / 2 - width * (np.arange(n) + .5)
    code = pd.factorize(data["dimension"])[0]
    fig, ax = canvas(f"{mean.idxmax()} is the strongest pillar, {mean.idxmin()} the weakest", "Sector radius = indicator score (0-100); outer arc = pillar mean", (6.6, 6.8), subplot_kw={"projection": "polar"})
    ax.bar(angle, 100, width=width * .95, color="#F0F3F6")
    ax.bar(angle, data["score"], width=width * .95, color=[PALETTE[c] for c in code])
    turn = np.linspace(0, 2 * np.pi, 200)
    for level in (25, 50, 75):
        ax.plot(turn, np.full(200, level), color="white", lw=.9, alpha=.8)
    for a, v, name in zip(angle, data["score"], data["indicator"]):
        wedge_text(ax, a, 122, f"{name} {v:.0f}", size=8.5)
    for c, (name, v) in enumerate(mean.items()):
        here = angle[code == c]
        ax.plot(np.linspace(here[0] + width * .45, here[-1] - width * .45, 40), [111] * 40, color=PALETTE[c], lw=9, solid_capstyle="butt")
    ax.set_ylim(0, 165)
    ax.axis("off")
    ax.legend(handles=[Patch(color=PALETTE[c], label=f"{k} · {v:.0f}") for c, (k, v) in enumerate(mean.items())], ncols=4, loc="lower center", bbox_to_anchor=(.5, -.03))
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
