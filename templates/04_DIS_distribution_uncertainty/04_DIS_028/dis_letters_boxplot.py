"""字母标记显著性箱线图

用箱线图与字母标记法展示多组非参数事后比较结果。

数据列（data/data.csv，示例为模拟数据）：treatment, biomass
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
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


def demo_data():
    rng = np.random.default_rng(28)
    rows = [[g, v] for g, m in (("CK", 2.1), ("N1", 2.5), ("N2", 3.2), ("N3", 3.3), ("NP", 4.1), ("NPK", 4.3)) for v in rng.gamma(20, m / 20, 22)]
    return pd.DataFrame(rows, columns=["treatment", "biomass"]).round(3)


def draw(data):
    names = data["treatment"].unique()
    part = [data.loc[data["treatment"] == n, "biomass"].to_numpy() for n in names]
    k, overall = len(part), stats.kruskal(*part)
    p = np.ones((k, k))
    pairs = list(combinations(range(k), 2))
    raw = np.array([stats.mannwhitneyu(part[i], part[j]).pvalue for i, j in pairs])
    holm = np.empty(len(raw))
    order = raw.argsort()
    holm[order] = np.minimum(np.maximum.accumulate(raw[order] * (len(raw) - np.arange(len(raw)))), 1)
    for (i, j), v in zip(pairs, holm):
        p[i, j] = p[j, i] = v
    ranked, mark, letter, reach = np.argsort([-np.median(v) for v in part]), [""] * k, 0, -1
    for i in range(k):
        j = max(m for m in range(i, k) if all(p[ranked[i], ranked[n]] >= .05 for n in range(i, m + 1)))
        if j > reach:
            for m in range(i, j + 1):
                mark[ranked[m]] += "abcdef"[letter]
            letter, reach = letter + 1, j
    fig, ax = canvas("Combined fertiliser gives the largest gain", f"Kruskal-Wallis H = {overall.statistic:.1f}, p = {overall.pvalue:.1e}; letters from Holm-adjusted rank-sum tests", (7, 4.6))
    rng = np.random.default_rng(0)
    for i, value in enumerate(part):
        shade = SEQ(.2 + .7 * i / (k - 1))
        ax.boxplot(value, positions=[i], widths=.52, showfliers=False, patch_artist=True, boxprops={"fc": shade, "ec": "none"},
                   medianprops={"color": "white", "lw": 2.2}, whiskerprops={"color": shade, "lw": 1.5}, capprops={"visible": False})
        ax.scatter(i + rng.uniform(-.13, .13, len(value)), value, s=9, color=INK, alpha=.4, lw=0, zorder=3)
        ax.text(i, value.max() + .15, mark[i], ha="center", weight="bold", size=11)
    ax.set(xticks=range(k), xticklabels=names, ylabel="Biomass, t/ha", ylim=(0, None))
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
