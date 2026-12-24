"""配对差值估计图

用配对连线和差值抽样分布展示处理效应及其区间。

数据列（data/data.csv，示例为模拟数据）：subject, before, after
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
    rng = np.random.default_rng(27)
    pre = rng.normal(142, 12, 24)
    return pd.DataFrame({"subject": np.arange(1, 25), "before": pre, "after": pre - rng.normal(8, 8, 24)}).round(1)


def draw(data):
    gap = (data["after"] - data["before"]).to_numpy()
    rng = np.random.default_rng(0)
    boot = rng.choice(gap, (6000, len(gap))).mean(1)
    low, high = np.quantile(boot, [.025, .975])
    fig, (left, right) = canvas(f"Blood pressure falls by {-gap.mean():.1f} mmHg", f"Left: paired readings; right: change per subject and bootstrap mean, 95% CI [{low:.1f}, {high:.1f}]", (7.4, 4.8), ncols=2)
    for down, row in zip(gap < 0, data.itertuples()):
        left.plot([0, 1], [row.before, row.after], color=PALETTE[0] if down else PALETTE[3], lw=1.2, alpha=.55, marker="o", ms=5, mec="white")
    left.plot([0, 1], data[["before", "after"]].mean(), color=INK, lw=3, marker="o", ms=9, mec="white")
    left.set(xticks=[0, 1], xticklabels=["Before", "After"], xlim=(-.2, 1.2), ylabel="Systolic pressure, mmHg")
    right.axhline(0, color=INK, lw=1)
    right.scatter(swarm(gap, 14, .15), gap, s=28, color=np.where(gap < 0, PALETTE[0], PALETTE[3]), alpha=.7, lw=0)
    grid = np.linspace(boot.min(), boot.max(), 200)
    d = stats.gaussian_kde(boot)(grid)
    right.fill_betweenx(grid, .6, .6 + .45 * d / d.max(), color=PALETTE[1], alpha=.45, lw=0)
    right.plot([.6, .6], [low, high], color=INK, lw=2.4)
    right.scatter(.6, gap.mean(), s=70, color=INK, zorder=3)
    right.set(xticks=[0, .75], xticklabels=["Change", "Mean change"], xlim=(-.35, 1.2), ylabel="Change, mmHg")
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
