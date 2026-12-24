"""渐变置信区间图

用渐变透明度表现估计值的不确定性，弱化硬边界误读。

数据列（data/data.csv，示例为模拟数据）：term, estimate, se
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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
    return pd.DataFrame({"term": ["Education", "Income", "Age", "Urban", "Household", "Distance", "Subsidy"],
                         "estimate": [.42, .28, -.12, .19, .05, -.36, .11], "se": [.08, .11, .05, .13, .09, .07, .04]})


def draw(data):
    data = data.sort_values("estimate").reset_index(drop=True)
    p = 2 * stats.norm.sf(np.abs(data["estimate"] / data["se"]))
    span = (data["estimate"] - 3.4 * data["se"]).min(), (data["estimate"] + 3.4 * data["se"]).max()
    grid = np.linspace(*span, 700)
    fig, ax = canvas(f"{(p < .05).sum()} of {len(data)} effects are clearly non-zero", "Ink fades with distance from the estimate; line = 95% confidence interval", (7, 4.5))
    for y, row in data.iterrows():
        color = PALETTE[0] if row["estimate"] > 0 else PALETTE[3]
        shade = LinearSegmentedColormap.from_list("fade", ["#FFFFFF", color])
        d = np.exp(-.5 * ((grid - row["estimate"]) / row["se"]) ** 2)
        ax.imshow(d[None], extent=(*span, y - .32, y + .32), cmap=shade, vmin=0, vmax=1.15, aspect="auto", zorder=1)
        ax.plot(row["estimate"] + np.array([-1.96, 1.96]) * row["se"], [y, y], color=INK, lw=1.3)
        ax.scatter(row["estimate"], y, s=46, color=INK, edgecolor="white", zorder=4)
        ax.text(1.01, y, f"{row['estimate']:+.2f}{stars(p[y])}", transform=ax.get_yaxis_transform(), va="center")
    ax.axvline(0, color=INK, lw=1)
    ax.set(yticks=data.index, yticklabels=data["term"], ylim=(-.6, len(data) - .4), xlim=span, xlabel="Standardised coefficient")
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
