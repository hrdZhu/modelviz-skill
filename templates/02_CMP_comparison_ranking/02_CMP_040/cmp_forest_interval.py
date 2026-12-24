"""森林区间图

用点估计、置信区间和权重方块汇总多项研究或分组效应。

数据列（data/data.csv，示例为模拟数据）：study, effect, se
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
    rng = np.random.default_rng(24)
    return pd.DataFrame({"study": [f"Study {c}, {y}" for c, y in zip("ABCDEFGHI", range(2014, 2023))],
                         "effect": rng.normal(-.28, .16, 9), "se": rng.uniform(.07, .22, 9)}).round(3)


def draw(data):
    fixed = 1 / data["se"] ** 2
    q = (fixed * (data["effect"] - np.average(data["effect"], weights=fixed)) ** 2).sum()
    tau2 = max(0, (q - len(data) + 1) / (fixed.sum() - (fixed ** 2).sum() / fixed.sum()))
    weight = 1 / (data["se"] ** 2 + tau2)
    pooled, half = np.average(data["effect"], weights=weight), 1.96 / np.sqrt(weight.sum())
    i2 = max(0, 1 - (len(data) - 1) / q)
    fig, ax = canvas(f"Pooled effect {pooled:.2f} [{pooled - half:.2f}, {pooled + half:.2f}]",
                     f"Random-effects model; I² = {i2:.0%}; square area = study weight", (7.4, 4.9))
    for y, (row, w) in enumerate(zip(data.itertuples(), weight / weight.sum())):
        ax.plot([row.effect - 1.96 * row.se, row.effect + 1.96 * row.se], [y, y], color=PALETTE[0], lw=1.6)
        ax.scatter(row.effect, y, marker="s", s=1100 * w, color=PALETTE[0], zorder=3)
        ax.text(1.02, y, f"{row.effect:+.2f} [{row.effect - 1.96 * row.se:+.2f}, {row.effect + 1.96 * row.se:+.2f}]   {w:.0%}",
                transform=ax.get_yaxis_transform(), va="center", size=8.5)
    n = len(data)
    ax.fill([pooled - half, pooled, pooled + half, pooled], [n + .3, n + .05, n + .3, n + .55], color=PALETTE[3])
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(pooled, color=PALETTE[3], lw=1, ls=":")
    ax.set(yticks=[*range(n), n + .3], yticklabels=[*data["study"], "Pooled"], ylim=(n + .9, -.6), xlabel="Standardised mean difference")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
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
