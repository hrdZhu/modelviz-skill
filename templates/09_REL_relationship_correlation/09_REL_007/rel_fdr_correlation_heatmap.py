"""FDR校正相关性分析图

用 FDR 校正后的相关性热图展示多变量显著相关关系。

数据列（data/data.csv，示例为模拟数据）：IL-6, TNF-α, CRP, Glucose, HbA1c, Insulin, LDL, HDL, TG, Urea, eGFR, Cystatin
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(7)
    f = rng.normal(size=(48, 4))
    X = f[:, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]] * .8 + .35 * f[:, [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]] + rng.normal(0, .75, (48, 12))
    return pd.DataFrame(X, columns=["IL-6", "TNF-α", "CRP", "Glucose", "HbA1c", "Insulin", "LDL", "HDL", "TG", "Urea", "eGFR", "Cystatin"]).round(4)


def draw(data):
    q_max, n = .05, data.shape[1]
    pairs = list(combinations(range(n), 2))
    r, p = np.array([stats.pearsonr(data.iloc[:, i], data.iloc[:, j]) for i, j in pairs]).T
    q = stats.false_discovery_control(p)
    fig, (ax, side) = canvas(f"{(q < q_max).sum()} of {len(p)} pairs survive the FDR correction", f"Filled = q < {q_max} (Benjamini-Hochberg); {((p < .05) & (q >= q_max)).sum()} pairs significant only before correction are outlined", (9.4, 5.6), ncols=2, width_ratios=[2.1, 1])
    for (i, j), a, b, c in zip(pairs, r, p, q):
        shade = DIV((a + 1) / 2) if c < q_max else "white"
        ax.add_patch(Rectangle((i - .47, j - .47), .94, .94, fc=shade, ec=PALETTE[1] if b < .05 <= c else HAIR if c >= q_max else "none", lw=1.6 if b < .05 <= c else .8))
        ax.text(i, j, f"{a:.2f}", ha="center", va="center", size=7.8, color=ink_on(shade) if c < q_max else "#A4AEB8")
    ax.set(xlim=(-.5, n - 1.4), ylim=(n - .4, .5), xticks=range(n - 1), yticks=range(1, n), xticklabels=data.columns[:-1], yticklabels=data.columns[1:], aspect="equal")
    ax.tick_params(axis="x", rotation=45, labelcolor=INK)
    ax.tick_params(axis="y", labelcolor=INK)
    bare(ax)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r", shrink=.55)
    s, rank = np.sort(p), np.arange(1, len(p) + 1)
    side.scatter(rank, s, s=14, color=np.where(np.sort(q) < q_max, PALETTE[0], "#B4BEC7"), lw=0, zorder=3)
    side.plot(rank, rank / len(p) * q_max, color=PALETTE[3], lw=1.5)
    side.text(len(p), q_max * 1.5, "BH threshold", ha="right", color=PALETTE[3], size=8)
    side.set(yscale="log", xlabel="Rank of p-value", ylabel="p-value", ylim=(max(s.min() / 3, 1e-14), 2))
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
