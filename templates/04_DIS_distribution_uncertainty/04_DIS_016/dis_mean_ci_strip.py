"""均值置信区间点图

用原始点条带加均值置信区间展示估计精度与组间差异。

数据列（data/data.csv，示例为模拟数据）：site, value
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


def demo_data():
    rng = np.random.default_rng(16)
    rows = [[f"Site {i + 1}", v] for i, (m, n) in enumerate(((5.2, 12), (6.1, 40), (4.4, 25), (7.3, 9), (5.8, 60), (6.9, 30))) for v in rng.normal(m, 1.4, n)]
    return pd.DataFrame(rows, columns=["site", "value"]).round(2)


def draw(data):
    table = data.groupby("site")["value"].agg(["mean", "sem", "count"]).sort_values("mean")
    half = table["sem"] * stats.t.ppf(.975, table["count"] - 1)
    grand, rng = data["value"].mean(), np.random.default_rng(0)
    clear = (table["mean"] - half > grand) | (table["mean"] + half < grand)
    fig, ax = canvas(f"{clear.sum()} sites differ from the overall mean", "Raw values, mean and 95% confidence interval; interval width reflects sample size", (6.8, 4.4))
    ax.axvline(grand, color=INK, lw=1, ls="--")
    for y, name in enumerate(table.index):
        value = data.loc[data["site"] == name, "value"]
        color = PALETTE[0] if clear[name] else MUTED
        ax.scatter(value, y + rng.uniform(-.17, .17, len(value)), s=13, color=color, alpha=.28, lw=0)
        ax.plot([table["mean"][name] - half[name], table["mean"][name] + half[name]], [y, y], color=color, lw=3.4, solid_capstyle="round")
        ax.scatter(table["mean"][name], y, s=74, color=color, edgecolor="white", lw=1.4, zorder=4)
        ax.text(1.01, y, f"n = {table['count'][name]}", transform=ax.get_yaxis_transform(), va="center", color=MUTED, size=8.5)
    ax.set(yticks=range(len(table)), yticklabels=table.index, xlabel="Nitrate, mg/L")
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
