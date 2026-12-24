"""置换重要性箱线图

用重复打乱特征后的性能下降分布评价特征重要性。

数据列（data/data.csv，示例为模拟数据）：Income, Debt, Tenure, Age, Savings, Calls, Visits, Region, Weekday, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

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
    rng = np.random.default_rng(18)
    X = rng.normal(size=(420, 9))
    y = 3 * X[:, 0] + 2 * X[:, 1] * (X[:, 1] > 0) - 1.6 * X[:, 2] + X[:, 3] * X[:, 0] + .6 * X[:, 4] + rng.normal(0, 1, 420)
    return pd.DataFrame(X, columns=["Income", "Debt", "Tenure", "Age", "Savings", "Calls", "Visits", "Region", "Weekday"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"].to_numpy()
    rng, drop, base = np.random.default_rng(0), [], []
    for train, test in KFold(5, shuffle=True, random_state=0).split(X):
        model = RandomForestRegressor(60, min_samples_leaf=2, random_state=0).fit(X.to_numpy()[train], y[train])
        base.append(r2_score(y[test], model.predict(X.to_numpy()[test])))
        for _ in range(8):
            row = []
            for j in range(X.shape[1]):
                Z = X.to_numpy()[test].copy()
                Z[:, j] = rng.permutation(Z[:, j])
                row.append(base[-1] - r2_score(y[test], model.predict(Z)))
            drop.append(row)
    drop = pd.DataFrame(drop, columns=X.columns)
    order = drop.median().sort_values().index
    useful = drop.quantile(.05) > 0
    fig, ax = canvas(f"{useful.sum()} of {len(order)} features genuinely improve the model", f"Loss of R² after shuffling one feature, 5 folds × 8 repeats; baseline R² = {np.mean(base):.2f}; grey = 5th percentile below zero", (7.4, 5))
    for i, c in enumerate(order):
        v, color = drop[c].to_numpy(), PALETTE[0] if useful[c] else "#A9B4BE"
        q = np.quantile(v, [.05, .25, .5, .75, .95])
        ax.plot(q[[0, 4]], [i, i], color=color, lw=1.4)
        ax.plot(q[[1, 3]], [i, i], color=color, lw=9, alpha=.45, solid_capstyle="butt")
        ax.scatter(v, i + swarm(v, 14, .26), s=9, color=color, lw=0, alpha=.7)
        ax.plot([q[2]] * 2, [i - .3, i + .3], color=INK, lw=2.2)
        ax.text(v.max() + .03, i, f"{q[2]:.3f}", va="center", weight="bold" if useful[c] else "normal")
    ax.axvline(0, color=INK, lw=.9)
    ax.set(yticks=range(len(order)), yticklabels=order, xlabel="Decrease in R²")
    ax.margins(x=.08)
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
