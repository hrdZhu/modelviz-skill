"""假设检验综合报告图

组合展示原始分布、残差诊断、均值差与检验结论。

数据列（data/data.csv，示例为模拟数据）：group, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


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
    rng = np.random.default_rng(13)
    return pd.DataFrame([[g, v] for g, m in (("A", 21), ("B", 23.5), ("C", 24), ("D", 28)) for v in rng.normal(m, 3, 30)], columns=["group", "value"]).round(2)


def draw(data):
    names = data["group"].unique()
    part = [data.loc[data["group"] == n, "value"].to_numpy() for n in names]
    main, equal, pair = stats.f_oneway(*part), stats.levene(*part), stats.tukey_hsd(*part)
    ci, resid = pair.confidence_interval(.95), np.sort(np.concatenate([v - v.mean() for v in part]))
    n, k = len(resid), len(part)
    fig, axes = canvas(f"Group means differ (F = {main.statistic:.1f}, p = {main.pvalue:.1e})", f"One-way ANOVA; Levene p = {equal.pvalue:.2f}, Shapiro p = {stats.shapiro(resid).pvalue:.2f} on residuals", (8.4, 6), nrows=2, ncols=2)
    a, b, c, d = axes.flat
    for i, v in enumerate(part):
        a.scatter(i + swarm(v, 16, .22), v, s=16, color=PALETTE[i], alpha=.65, lw=0)
        half = stats.t.ppf(.975, len(v) - 1) * stats.sem(v)
        a.errorbar(i + .34, v.mean(), half, color=INK, marker="o", ms=6, capsize=0)
    a.set(xticks=range(k), xticklabels=names, ylabel="Response")
    panel(a, "a  Data, mean and 95% CI")
    q = stats.norm.ppf((np.arange(1, n + 1) - .5) / n)
    b.plot(q, q * resid.std(ddof=1), color=INK, lw=1)
    b.scatter(q, resid, s=12, color=PALETTE[0], lw=0)
    b.set(xlabel="Normal quantile", ylabel="Residual")
    panel(b, "b  Residual normality")
    pairs = list(combinations(range(k), 2))
    for y, (i, j) in enumerate(pairs):
        hot = pair.pvalue[i, j] < .05
        c.plot([ci.low[j, i], ci.high[j, i]], [y, y], color=PALETTE[3] if hot else MUTED, lw=2.4)
        c.scatter(pair.statistic[j, i], y, s=44, color=PALETTE[3] if hot else MUTED, zorder=3)
    c.axvline(0, color=INK, lw=1, ls="--")
    c.set(yticks=range(len(pairs)), yticklabels=[f"{names[j]} − {names[i]}" for i, j in pairs], ylim=(len(pairs) - .5, -.5), xlabel="Difference in means")
    panel(c, "c  Tukey intervals (red = significant)")
    top = max(main.statistic * 1.15, 6)
    grid = np.linspace(0, top, 400)
    f = stats.f(k - 1, n - k)
    crit = f.ppf(.95)
    d.fill_between(grid, f.pdf(grid), color="#DCE4EB", lw=0)
    d.fill_between(grid[grid > crit], f.pdf(grid[grid > crit]), color=PALETTE[3], alpha=.6, lw=0)
    d.axvline(main.statistic, color=INK, lw=1.6)
    d.text(main.statistic, f.pdf(grid).max() * .9, "observed F ", ha="right")
    d.text(crit, f.pdf(crit) + .05, f"critical {crit:.2f}", color=PALETTE[3])
    d.set(xlabel=f"F({k - 1}, {n - k})", yticks=[], ylim=(0, None), xlim=(0, top))
    panel(d, "d  Test statistic")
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
