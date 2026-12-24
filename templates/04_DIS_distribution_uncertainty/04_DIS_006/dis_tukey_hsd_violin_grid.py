"""Tukey HSD检验小提琴图

用多面板小提琴图展示 Tukey HSD 多重比较后的组间差异。

数据列（data/data.csv，示例为模拟数据）：trait, group, value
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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    rng = np.random.default_rng(6)
    shift = {"Yield": (0, 3, 6, 6.5, 9), "Protein": (0, .5, 1, 4, 5), "Starch": (0, -2, 1, 2, 4.5), "Oil": (0, 0, 3.5, 4, 1), "Fibre": (5, 4.5, 2, 1.5, 0), "Ash": (1, 4, 4.5, 0, 6)}
    rows = [[m, g, rng.normal(30 + d, 2.4)] for m, ds in shift.items() for g, d in zip(["CK", "N1", "N2", "N3", "N4"], ds) for _ in range(40)]
    return pd.DataFrame(rows, columns=["trait", "group", "value"]).round(2)


def letters(p, order, alpha=.05):
    """Compact letter display from a pairwise p-value matrix (groups sharing a letter do not differ)."""
    n, cliques = len(order), []
    for i in range(n):
        j = i
        while j + 1 < n and all(p[order[k], order[j + 1]] >= alpha for k in range(i, j + 1)):
            j += 1
        if not cliques or j > cliques[-1][1]:
            cliques.append((i, j))
    label = [""] * n
    for c, (i, j) in enumerate(cliques):
        for k in range(i, j + 1):
            label[order[k]] += "abcdefgh"[c]
    return label


def draw(data):
    traits, groups = data["trait"].unique(), data["group"].unique()
    tones = ["#264E70", "#3C91A6", "#7BC8A4", "#F4B860", "#D8576B"]
    tests = {t: [data.query("trait == @t and group == @g")["value"].to_numpy() for g in groups] for t in traits}
    differ = sum(stats.f_oneway(*v).pvalue < .001 for v in tests.values())
    fig, axes = canvas(f"Nitrogen level changes {differ} of {len(traits)} grain traits", "Groups sharing a letter are not different (Tukey HSD, α = 0.05); white bar = quartiles, dot = mean ± 95% CI", (9.6, 6.8), nrows=2, ncols=3)
    for k, (ax, trait) in enumerate(zip(axes.flat, traits)):
        part = tests[trait]
        f, p = stats.f_oneway(*part)
        mark = letters(stats.tukey_hsd(*part).pvalue, np.argsort([-v.mean() for v in part]))
        for i, (value, c) in enumerate(zip(part, tones)):
            for body in ax.violinplot([value], positions=[i], widths=.92, showextrema=False)["bodies"]:
                body.set(facecolor=c, alpha=.88, edgecolor=INK, lw=.7)
            ax.scatter(i + swarm(value, 18, .2), value, s=3, color="white", alpha=.55, lw=0)
            ax.plot([i, i], np.quantile(value, [.25, .75]), color="white", lw=6, solid_capstyle="butt")
            half = stats.t.ppf(.975, len(value) - 1) * stats.sem(value)
            ax.errorbar(i, value.mean(), half, color=INK, marker="o", ms=4, lw=1.4)
            ax.text(i, value.max() + 1, mark[i], ha="center", weight="bold", size=9.5)
        ax.axhline(part[0].mean(), color=MUTED, lw=.8, ls=":")
        ax.set_xticks(range(len(groups)), groups)
        ax.margins(y=.14)
        ax.spines[:].set_visible(True)
        ax.set_ylabel(f"{trait}, g/kg", size=8.5, labelpad=2)
        ax.text(.02, .03, f"F = {f:.1f}{stars(p)}", transform=ax.transAxes, size=8, color=MUTED)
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
