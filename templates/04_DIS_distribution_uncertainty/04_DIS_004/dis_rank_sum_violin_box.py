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
    shape = {"Urban": (3.55, .33), "Suburb": (3.35, .3), "Farm": (3.12, .34), "Forest": (2.85, .3), "Coast": (2.98, .26)}
    return pd.DataFrame([[g, v] for g, (m, s) in shape.items() for v in rng.lognormal(m, s, 120)], columns=["group", "value"]).round(2)


def draw(data):
    groups = list(data["group"].unique())
    part = [data.loc[data["group"] == g, "value"].to_numpy() for g in groups]
    p = [stats.mannwhitneyu(part[0], v).pvalue for v in part[1:]]
    order = np.argsort([np.median(v) for v in part])
    fig, ax = canvas(f"{groups[order[-1]]} exposure is highest, {groups[order[0]].lower()} lowest", f"Half violin, box and every sample (n = {len(part[0])} each); brackets = rank-sum test against {groups[0].lower()}", (7.6, 6.6))
    tones = ["#C8374A", "#F0913A", "#E6C229", "#2A9D8F", "#3D6FB6", "#7B4EA3"]
    lo, hi = data["value"].min(), data["value"].max()
    grid = np.linspace(lo - 2, hi + 2, 300)
    for k, (value, c) in enumerate(zip(part, tones)):
        d = stats.gaussian_kde(value)(grid)
        ax.fill_betweenx(grid, k + .1, k + .1 + d / d.max() * .4, color=c, alpha=.35, lw=0)
        ax.plot(k + .1 + d / d.max() * .4, grid, color=c, lw=1.3)
        for q in np.quantile(value, [.25, .5, .75]):
            ax.plot([k + .1, k + .1 + np.interp(q, grid, d) / d.max() * .4], [q, q], color="white", lw=1.2)
        ax.scatter(k - .24 + .5 * swarm(value, 34, .3), value, s=9, color=c, alpha=.75, lw=0)
        ax.boxplot([value], positions=[k + .02], widths=.13, patch_artist=True, showfliers=False, boxprops={"facecolor": c, "edgecolor": INK, "lw": .9}, medianprops={"color": "white", "lw": 1.6})
        ax.scatter(k + .02, value.mean(), marker="D", s=20, color="white", edgecolor=INK, lw=.8, zorder=6)
        ax.text(k + .2, lo - .045 * (hi - lo), f"median {np.median(value):.1f}", ha="center", size=8, color=c, weight="bold")
    for k, q in enumerate(p):
        y = hi + (.05 + .065 * k) * (hi - lo)
        ax.plot([0, 0, k + 1, k + 1], [y - 1, y, y, y - 1], color=INK, lw=.9)
        ax.text((k + 1) / 2, y, stars(q) or "n.s.", ha="center", va="bottom", size=9)
    ax.set_xticks(range(len(groups)), groups, size=10)
    ax.set(ylabel="PM2.5 exposure, µg/m³", xlim=(-.6, len(groups) - .35))
    ax.spines[:].set_visible(True)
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
