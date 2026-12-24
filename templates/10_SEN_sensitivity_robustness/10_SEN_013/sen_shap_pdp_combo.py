"""SHAP与PDP组合图

用 SHAP 与 PDP 组合展示特征重要性和平均边际效应。

数据列（data/data.csv，示例为模拟数据）：Fertiliser, Temperature, Rainfall, pH, Clay, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import GradientBoostingRegressor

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def shapley(predict, X, rounds=24, seed=0):
    """Permutation-sampling Shapley values (row x feature), background drawn from ``X``."""
    rng, X = np.random.default_rng(seed), np.asarray(X, float)
    n, p = X.shape
    total = np.zeros((n, p))
    for _ in range(rounds):
        mixed = X[rng.integers(0, n, n)].copy()
        before = predict(mixed)
        for j in rng.permutation(p):
            mixed[:, j] = X[:, j]
            after = predict(mixed)
            total[:, j] += after - before
            before = after
    return total / rounds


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
    X = np.c_[rng.uniform(0, 300, 300), rng.uniform(5, 35, 300), rng.uniform(100, 900, 300), rng.uniform(4, 9, 300), rng.uniform(0, 40, 300)]
    y = 6 * (1 - np.exp(-X[:, 0] / 80)) - .02 * (X[:, 1] - 23) ** 2 + .004 * X[:, 2] - .4 * (X[:, 3] - 6.5) ** 2 + rng.normal(0, .35, 300)
    return pd.DataFrame(X, columns=["Fertiliser", "Temperature", "Rainfall", "pH", "Clay"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=140, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 20), columns=X.columns)
    weight = phi.abs().mean().sort_values(ascending=False)
    fig, axes = canvas("Shapley values and partial dependence tell the same story", "Left: Shapley distribution; middle: importance; right: mean prediction (PDP) with individual curves", (9.4, 7), nrows=len(weight), ncols=3, width_ratios=[1.6, .9, 1.5], sharex=False)
    left, right = np.quantile(phi.to_numpy(), [.0005, .9995])
    for (a, b, c), name in zip(axes, weight.index):
        a.axvline(0, color=INK, lw=.8)
        a.scatter(phi[name], swarm(phi[name], 40), c=X[name], cmap=DIV, s=8, lw=0)
        a.set(xlim=(left, right), ylim=(-.7, .7), yticks=[])
        a.spines["left"].set_visible(False)
        a.text(-.03, .5, name, transform=a.transAxes, ha="right", va="center", weight="bold")
        b.barh(0, weight[name], height=.5, color=PALETTE[0])
        b.text(weight[name], 0, f" {weight[name]:.2f}", va="center")
        b.set(xlim=(0, weight.max() * 1.3), ylim=(-.7, .7), yticks=[])
        grid = np.linspace(*np.quantile(X[name], [.02, .98]), 30)
        Z = np.repeat(X.to_numpy()[None, :60], 30, 0)
        Z[:, :, X.columns.get_loc(name)] = grid[:, None]
        ice = model.predict(Z.reshape(-1, X.shape[1])).reshape(30, 60)
        c.plot(grid, ice[:, ::3], color="#D3DCE4", lw=.7)
        c.plot(grid, ice.mean(1), color=PALETTE[1], lw=2.4)
        c.set_xlabel(name)
        for ax in (a, b):
            ax.tick_params(labelbottom=name == weight.index[-1])
    axes[-1, 0].set_xlabel("Shapley value")
    axes[-1, 1].set_xlabel("Mean |Shapley value|")
    for ax, text in zip(axes[0], ("Shapley values", "Importance", "Partial dependence")):
        panel(ax, text)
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
