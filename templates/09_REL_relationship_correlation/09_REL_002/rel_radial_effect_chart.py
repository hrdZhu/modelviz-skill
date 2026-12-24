"""环形效应图

用环形效应图展示不同变量在多组中的标准化效应方向与大小。

数据列（data/data.csv，示例为模拟数据）：zone, factor, effect, se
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


def demo_data():
    rng = np.random.default_rng(2)
    names = ["Rain", "Heat", "Wind", "Soil N", "Soil P", "pH", "Clay", "Slope", "Roads", "Farmland", "Grazing", "Income"]
    base = np.array([.62, -.4, -.12, .45, .3, -.18, .1, -.35, -.28, .22, -.55, .16])
    return pd.DataFrame([[g, n, b + rng.normal(0, .14), .08 + .04 * rng.random()] for g in ("Humid", "Semi-arid", "Arid") for n, b in zip(names, base)], columns=["zone", "factor", "effect", "se"]).round(3)


def draw(data):
    zones, factors = data["zone"].unique(), data["factor"].unique()
    step, base = 2 * np.pi / (len(factors) + 1), 1.0
    fig, ax = canvas(f"{data.groupby('factor')['effect'].mean().abs().idxmax()} keeps a strong effect in every zone", "Bars leave the zero ring outward (positive) or inward (negative); whisker = 95% interval, faded = not significant", (7.2, 6.8), subplot_kw={"projection": "polar"})
    ax.set(theta_offset=np.pi / 2, theta_direction=-1, ylim=(0, 2.05))
    turn = np.linspace(.4 * step, 2 * np.pi - .4 * step, 300)
    for v in (-.5, 0, .5):
        ax.plot(turn, np.full(300, base + v), color=INK if v == 0 else HAIR, lw=1.3 if v == 0 else .9, zorder=1)
        ax.text(0, base + v, f"{v:+.1f}" if v else "0", ha="center", va="center", size=8, color=MUTED)
    width = step * .8 / len(zones)
    for k, f in enumerate(factors):
        a = (k + 1) * step
        if k % 2 == 0:
            ax.bar(a, 1.72, width=step, bottom=.2, color="#F5F7F9", lw=0, zorder=0)
        for g, zone in enumerate(zones):
            row = data[(data["zone"] == zone) & (data["factor"] == f)].iloc[0]
            t = a + (g - (len(zones) - 1) / 2) * width
            sure = abs(row["effect"]) > 1.96 * row["se"]
            ax.bar(t, row["effect"], width=width * .86, bottom=base, color=PALETTE[g], alpha=1 if sure else .3, lw=0, zorder=2)
            ax.plot([t, t], base + row["effect"] + np.array([-1.96, 1.96]) * row["se"], color=INK, lw=.8, zorder=3)
        ax.text(a, 2.05, f, ha="center", va="center", weight="bold", size=9)
    ax.set_axis_off()
    fig.legend(handles=[Patch(color=PALETTE[g], label=z) for g, z in enumerate(zones)], loc="lower right", ncols=1)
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
