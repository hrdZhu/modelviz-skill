"""多组韦恩图

用多组韦恩图展示集合之间的交集、并集和特有元素。

数据列（data/data.csv，示例为模拟数据）：panel, item, Drought, Salt, Cold
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle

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
    rng = np.random.default_rng(2)
    rows = []
    for panel_name in ("Leaf", "Root", "Seed"):
        base = rng.random((400, 1))
        hit = base * .5 + rng.random((400, 3)) * .5 > np.array([.55, .6, .5])
        rows += [[panel_name, f"g{i}", *map(int, h)] for i, h in enumerate(hit)]
    return pd.DataFrame(rows, columns=["panel", "item", "Drought", "Salt", "Cold"])


def draw(data):
    sets, names = data.columns[2:5], data["panel"].unique()
    centre = np.array([[-.5, .32], [.5, .32], [0, -.52]])
    spots = {(1, 0, 0): (-.95, .5), (0, 1, 0): (.95, .5), (0, 0, 1): (0, -1.05), (1, 1, 0): (0, .68), (1, 0, 1): (-.5, -.2), (0, 1, 1): (.5, -.2), (1, 1, 1): (0, .05)}
    fig, axes = canvas("A shared stress response exists in every tissue", "Genes per region of overlap; bold = common to all three stresses", (9, 3.9), ncols=len(names))
    for ax, name in zip(axes, names):
        part = data[data["panel"] == name]
        count = part.groupby(list(sets)).size()
        any_hit = int((part[sets].sum(axis=1) > 0).sum())
        for k, (x, y) in enumerate(centre):
            ax.add_patch(Circle((x, y), .92, fc=PALETTE[k], alpha=.24, lw=0))
            ax.add_patch(Circle((x, y), .92, fill=False, ec=PALETTE[k], lw=1.6))
        for key, (x, y) in spots.items():
            v = int(count.get(key, 0))
            core = sum(key) == 3
            ax.text(x, y, f"{v}\n{v / any_hit:.0%}" if core else v, ha="center", va="center", size=12 if core else 10, weight="bold" if core else "normal")
        for (x, y), label, k in zip(((-1.05, 1.32), (1.05, 1.32), (0, -1.62)), sets, range(3)):
            ax.text(x, y, f"{label} ({part[label].sum()})", ha="center", color=PALETTE[k] if k != 1 else "#A86C10", weight="bold")
        ax.set(xlim=(-1.65, 1.65), ylim=(-1.8, 1.6), aspect="equal")
        ax.axis("off")
        panel(ax, f"{name} · {any_hit} genes")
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
