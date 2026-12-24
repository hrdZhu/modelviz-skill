"""交叉验证得分分布图

用重复交叉验证得分分布与配对比较评价模型差异。

数据列（data/data.csv，示例为模拟数据）：split, Ridge, KNN, SVR, Forest, Boosting
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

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
    rng = np.random.default_rng(19)
    fold = rng.normal(0, .025, 50)
    return pd.DataFrame({"split": range(50)} | {n: m + fold + rng.normal(0, s, 50) for n, m, s in (("Ridge", .71, .012), ("KNN", .69, .03), ("SVR", .765, .016), ("Forest", .80, .018), ("Boosting", .825, .015))}).round(4)


def draw(data):
    score = data.drop(columns="split")
    order = score.mean().sort_values().index
    best, n = order[-1], len(score)
    fig, (left, right) = canvas(f"{best} leads on {np.mean(score.idxmax(axis=1) == best):.0%} of the splits", f"{n} repeated cross-validation splits; right panel uses the variance-corrected paired t interval", (8.8, 4.5), ncols=2, sharey=True, width_ratios=[1.4, 1])
    for y, name in enumerate(order):
        v, color = score[name].to_numpy(), PALETTE[0] if name == best else "#91A6B8"
        left.scatter(v, y + swarm(v, 18, .24), s=14, color=color, alpha=.75, lw=0)
        left.plot([v.mean()] * 2, [y - .33, y + .33], color=INK, lw=2.4)
        left.text(v.max() + .008, y, f"{v.mean():.3f}", va="center", weight="bold")
        if name != best:
            gap = v - score[best].to_numpy()
            half = stats.t.ppf(.975, n - 1) * np.sqrt((1 / n + .25) * gap.var(ddof=1))  # Nadeau-Bengio, 5-fold test share
            right.plot([gap.mean() - half, gap.mean() + half], [y, y], color=PALETTE[3] if gap.mean() + half < 0 else MUTED, lw=3)
            right.scatter(gap.mean(), y, s=60, color=PALETTE[3] if gap.mean() + half < 0 else MUTED, zorder=3)
    right.axvline(0, color=INK, lw=1, ls="--")
    left.set(yticks=range(len(order)), yticklabels=order, xlabel="R² per split")
    right.set_xlabel(f"R² difference from {best}")
    for ax in (left, right):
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
