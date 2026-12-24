"""渐变单因子条形图

用多小图渐变条形图展示单因子效应大小、排序和显著性。

数据列（data/data.csv，示例为模拟数据）：outcome, factor, effect, p
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(5)
    rows = []
    for outcome in ["Yield", "Biomass", "Nitrogen uptake"]:
        for f in ["Irrigation", "Nitrogen", "Density", "Tillage", "Cultivar", "Mulch", "Sowing"]:
            e = rng.gamma(2, 1.6)
            rows.append([outcome, f, e, np.exp(-e * rng.uniform(.8, 2))])
    return pd.DataFrame(rows, columns=["outcome", "factor", "effect", "p"]).round(4)


def draw(data):
    outcomes = data["outcome"].unique()
    fig, axes = canvas("Single-factor effects ranked within each outcome",
                       "Shade follows effect size; * p<0.05  ** p<0.01  *** p<0.001", (8.4, 3.9), ncols=len(outcomes))
    peak = data["effect"].max()
    for ax, outcome in zip(axes, outcomes):
        part = data[data["outcome"] == outcome].sort_values("effect").reset_index(drop=True)
        for y, row in part.iterrows():
            fade = np.linspace(.08, .08 + .87 * row["effect"] / peak, 128)[None]
            ax.imshow(fade, extent=(0, row["effect"], y - .31, y + .31), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
            ax.text(row["effect"] + peak * .02, y, f"{row['effect']:.1f} {stars(row['p'])}", va="center", size=8)
        ax.set(xlim=(0, peak * 1.25), ylim=(-.6, len(part) - .4), xlabel="Effect size", yticks=range(len(part)),
               yticklabels=part["factor"])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        panel(ax, outcome)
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
