"""秩和检验分布图

用小提琴、箱线和散点展示两组分布差异及秩和检验显著性。

数据列（data/data.csv，示例为模拟数据）：group, value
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
    rng = np.random.default_rng(4)
    return pd.DataFrame({"group": ["Urban"] * 70 + ["Rural"] * 60, "value": np.r_[rng.lognormal(3.5, .35, 70), rng.lognormal(3.15, .4, 60)]}).round(2)


def draw(data):
    names = data["group"].unique()
    a, b = (data.loc[data["group"] == g, "value"].to_numpy() for g in names)
    test = stats.mannwhitneyu(a, b)
    effect = 2 * test.statistic / (len(a) * len(b)) - 1
    fig, ax = canvas(f"{names[0]} exposure is higher than {names[1].lower()}", f"Wilcoxon rank-sum U = {test.statistic:.0f}, p = {test.pvalue:.1e}, rank-biserial r = {effect:.2f}", (5.8, 5))
    top = data["value"].max()
    for k, value in enumerate((a, b)):
        grid = np.linspace(value.min() - 4, value.max() + 4, 200)
        density, side = stats.gaussian_kde(value)(grid), 2 * k - 1
        ax.fill_betweenx(grid, k + side * .16, k + side * (.16 + .38 * density / density.max()), color=PALETTE[k], alpha=.35, lw=0)
        ax.scatter(k - side * .2 + swarm(value, width=.09), value, s=15, color=PALETTE[k], alpha=.75, lw=0)
        q = np.percentile(value, [25, 50, 75])
        ax.plot([k, k], np.percentile(value, [5, 95]), color=INK, lw=1.2)
        ax.plot([k, k], q[[0, 2]], color=INK, lw=8, solid_capstyle="butt")
        ax.scatter(k, q[1], s=34, color="white", zorder=4)
    ax.plot([0, 0, 1, 1], top * np.array([1.05, 1.08, 1.08, 1.05]), color=INK, lw=1)
    ax.text(.5, top * 1.085, stars(test.pvalue) or "n.s.", ha="center", size=12)
    ax.set(xticks=[0, 1], xticklabels=[f"{n}\nn = {len(v)}" for n, v in zip(names, (a, b))], ylabel="PM2.5 exposure, µg/m³", xlim=(-.65, 1.65), ylim=(0, top * 1.17))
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
