"""SHAP重要性与头部依赖图

用 SHAP 总结图和头部特征依赖小图展示关键变量的局部效应。

数据列（data/data.csv，示例为模拟数据）：PM2.5, Ozone, Humidity, Wind, NO2, SO2, CO, Pressure, Rain, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(320, 9))
    y = 2.4 * np.tanh(X[:, 0]) + 1.3 * X[:, 1] ** 2 - 1.6 * X[:, 2] + 1.1 * np.sin(2 * X[:, 3]) + .4 * X[:, 4] + rng.normal(0, .4, 320)
    return pd.DataFrame(X, columns=["PM2.5", "Ozone", "Humidity", "Wind", "NO2", "SO2", "CO", "Pressure", "Rain"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=130, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 20), columns=X.columns)
    weight = phi.abs().mean().sort_values(ascending=False)
    fig, ax = canvas(f"{weight.index[0]} and {weight.index[1]} lead, each with its own response shape", "Left: Shapley summary of all features; right: dependence of the four strongest with local trend", (10, 5.4), mosaic="sab;scd", width_ratios=[1.35, 1, 1])
    bee = ax["s"]
    for i, c in enumerate(weight.index):
        bee.barh(i, weight[c], left=0, height=.8, color="#EDF1F4", lw=0, zorder=0)
        bee.scatter(phi[c], i + swarm(phi[c], 36, .36), c=X[c].rank(pct=True), cmap=DIV, s=7, lw=0)
    bee.axvline(0, color=INK, lw=.9)
    bee.set(yticks=range(len(weight)), yticklabels=weight.index, ylim=(len(weight) - .4, -.6), xlabel="Shapley value (grey bar = mean |value|)")
    bee.tick_params(axis="y", length=0, labelcolor=INK)
    bee.spines["left"].set_visible(False)
    for k, (key, c) in enumerate(zip("abcd", weight.index)):
        a, x = ax[key], X[c]
        a.axhline(0, color=INK, lw=.8)
        a.scatter(x, phi[c], c=x.rank(pct=True), cmap=DIV, s=10, lw=0)
        grid = np.linspace(*np.quantile(x, [.01, .99]), 70)
        a.plot(grid, smooth(x, phi[c], grid, .2), color=INK, lw=1.9)
        a.set_xlabel(c)
        panel(a, f"{k + 1}  {c}")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, 1), DIV), bee, "Feature value (rank)", location="bottom", shrink=.55)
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
