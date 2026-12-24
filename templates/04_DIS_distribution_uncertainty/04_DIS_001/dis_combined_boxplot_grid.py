"""组合箱线图

用多面板箱线图比较多个数据集或指标在分组间的分布差异。

数据列（data/data.csv，示例为模拟数据）：indicator, group, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(1)
    rows = [[m, g, rng.normal(50 + 6 * k + 8 * (j == 2) * (k > 1), 7) + rng.exponential(3)]
            for k, m in enumerate(["Nitrogen", "Phosphorus", "Potassium", "Organic C", "Moisture", "Density"])
            for j, g in enumerate(["CK", "Low", "Mid", "High"]) for _ in range(35)]
    return pd.DataFrame(rows, columns=["indicator", "group", "value"]).round(2)


def draw(data):
    groups, names = data["group"].unique(), data["indicator"].unique()
    fig, axes = canvas("Treatment response of six soil indicators", "Median, quartile box, 1.5 IQR whiskers and outliers; H = Kruskal-Wallis statistic",
                       (8.4, 5.4), nrows=2, ncols=3)
    for ax, name in zip(axes.flat, names):
        part = [data.query("indicator == @name and group == @g")["value"].to_numpy() for g in groups]
        for k, value in enumerate(part):
            q1, med, q3 = np.percentile(value, [25, 50, 75])
            span = 1.5 * (q3 - q1)
            core = value[(value >= q1 - span) & (value <= q3 + span)]
            ax.plot([k, k], [core.min(), core.max()], color=PALETTE[k], lw=1.4)
            ax.add_patch(FancyBboxPatch((k - .27, q1), .54, q3 - q1, boxstyle="round,pad=0,rounding_size=.1", fc=PALETTE[k], alpha=.35, lw=0,
                                        mutation_aspect=(q3 - q1) / .54))
            ax.plot([k - .27, k + .27], [med, med], color=PALETTE[k], lw=3, solid_capstyle="butt")
            out = np.setdiff1d(value, core)
            ax.scatter([k] * len(out), out, s=16, facecolor="none", edgecolor=PALETTE[k])
        test = stats.kruskal(*part)
        panel(ax, name)
        ax.set_title(f"H = {test.statistic:.1f}{stars(test.pvalue)}", loc="right", size=8, color=MUTED)
        ax.set(xticks=range(len(groups)), xticklabels=groups)
        ax.grid(axis="y")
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
