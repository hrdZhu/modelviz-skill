"""带显著性标记与误差棒的环形柱状图

用环形柱状图、误差棒和显著性标记比较多组均值差异。

数据列（data/data.csv，示例为模拟数据）：species, treatment, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(5)
    rows = [[f"{b}", t, rng.normal(m * (1 + .22 * j), 5)] for b, m in zip(["Oak", "Pine", "Birch", "Maple", "Larch", "Beech"], (30, 44, 26, 38, 50, 34))
            for j, t in enumerate(["Ambient", "Warmed", "Warmed + N"]) for _ in range(9)]
    return pd.DataFrame(rows, columns=["species", "treatment", "value"]).round(2)


def draw(data):
    blocks, kinds = data["species"].unique(), data["treatment"].unique()
    step, hole = 2 * np.pi / (len(blocks) * (len(kinds) + 1)), 26
    fig, ax = canvas("Warming with nitrogen lifts growth in most species", "Mean ± s.d., n = 9; stars compare with the ambient plot (Welch t-test)", (6.2, 6.6), subplot_kw={"projection": "polar"})
    top = data["value"].max()
    turn = np.linspace(0, 2 * np.pi, 200)
    for level in (20, 40, 60):
        ax.plot(turn, np.full(200, hole + level), color=HAIR, lw=.9)
        ax.text(np.pi / 2 + step * .1, hole + level, level, size=7, color=MUTED, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": .5})
    for i, name in enumerate(blocks):
        part = [data.query("species == @name and treatment == @t")["value"] for t in kinds]
        for j, value in enumerate(part):
            a = np.pi / 2 - step * (i * (len(kinds) + 1) + j + 1)
            ax.bar(a, value.mean(), width=step * .9, bottom=hole, color=PALETTE[j], label=kinds[j] if i == 0 else None)
            ax.plot([a, a], [hole + value.mean() - value.std(), hole + value.mean() + value.std()], color=INK, lw=1.3)
            if j:
                p = stats.ttest_ind(value, part[0], equal_var=False).pvalue
                ax.text(a, hole + value.mean() + value.std() + 5, stars(p), ha="center", va="center", rotation=np.degrees(a) - 90)
        mid = np.pi / 2 - step * (i * (len(kinds) + 1) + (len(kinds) + 1) / 2)
        ax.text(mid, hole * .68, name, ha="center", va="center", weight="bold", size=8.5)
    ax.set_ylim(0, hole + top * 1.12)
    ax.axis("off")
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, -.05))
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
