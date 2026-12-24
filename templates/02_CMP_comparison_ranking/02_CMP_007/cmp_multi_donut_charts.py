"""多组环形图

用多组环形图并排展示多个对象的类别占比结构。

数据列（data/data.csv，示例为模拟数据）：city, sector, emission
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Wedge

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
    rng = np.random.default_rng(7)
    kinds = ["Transport", "Industry", "Residential", "Services"]
    rows = [[c, k, v] for c in ["City A", "City B", "City C", "City D", "City E", "City F"]
            for k, v in zip(kinds, rng.dirichlet((3, 4, 3, 2)) * rng.uniform(20, 90))]
    return pd.DataFrame(rows, columns=["city", "sector", "emission"]).round(2)


def draw(data):
    wide = data.pivot(index="city", columns="sector", values="emission")[data["sector"].unique()]
    fig, axes = canvas("The leading emission source differs by city",
                       "Highlighted arc = largest sector; centre = total emissions, Mt", (7.6, 5.4), nrows=2, ncols=3)
    for ax, (city, row) in zip(axes.flat, wide.iterrows()):
        lead, start = row.to_numpy().argmax(), 90
        for k, value in enumerate(row):
            sweep = 360 * value / row.sum()
            ax.add_patch(Wedge((0, 0), 1.08 if k == lead else 1, start - sweep + 1.2, start - 1.2,
                               width=.4 if k == lead else .26, color=PALETTE[k], alpha=1 if k == lead else .55))
            if k == lead:
                mid = np.radians(start - sweep / 2)
                ax.text(.88 * np.cos(mid), .88 * np.sin(mid), f"{value / row.sum():.0%}", ha="center", va="center",
                        color=INK if k == 1 else "white", weight="bold", size=9)
            start -= sweep
        ax.text(0, .06, f"{row.sum():.0f}", ha="center", va="center", size=16, weight="bold")
        ax.text(0, -.24, city, ha="center", va="center", color=MUTED)
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
        ax.axis("off")
    fig.legend(handles=[Patch(color=PALETTE[k], label=n) for k, n in enumerate(wide)], ncols=4, loc="outside lower center")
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
