"""SHAP特征重要性与依赖组合图

用 SHAP 重要性、依赖散点和局部曲线组合展示特征效应。

数据列（data/data.csv，示例为模拟数据）：Temperature, Moisture, Light, pH, Salinity, Depth, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (320, 6)) * [40, 1, 100, 14, 5, 30]
    y = 12 / (1 + np.exp(-(X[:, 0] - 18) / 3)) + 6 * X[:, 1] - .002 * (X[:, 2] - 55) ** 2 + .1 * X[:, 5] + rng.normal(0, .7, 320)
    return pd.DataFrame(X, columns=["Temperature", "Moisture", "Light", "pH", "Salinity", "Depth"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=150, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 24), columns=X.columns)
    weight = phi.abs().mean().sort_values(ascending=False)
    fig, ax = canvas(f"{weight.index[0]} dominates and acts through a threshold", "Mean |Shapley value| of every feature, and dependence curves of the leading three", (9.6, 5.2), mosaic="iaa;ibc", width_ratios=[1, .8, .8])
    bar = ax["i"]
    bar.barh(weight.index, weight, height=.6, color=[PALETTE[k] if k < 3 else "#C5D0DA" for k in range(len(weight))])
    bar.invert_yaxis()
    for i, v in enumerate(weight):
        bar.text(v + weight.max() * .02, i, f"{v:.2f}", va="center")
    bar.set(xlabel="Mean |Shapley value|", xlim=(0, weight.max() * 1.18))
    bar.tick_params(axis="y", length=0, labelcolor=INK)
    for k, key in enumerate("abc"):
        a, c = ax[key], weight.index[k]
        x, v = X[c].to_numpy(), phi[c].to_numpy()
        a.axhline(0, color=INK, lw=.9)
        a.scatter(x, v, s=13, color=PALETTE[k], alpha=.45, lw=0)
        grid = np.linspace(*np.quantile(x, [.01, .99]), 120)
        line = smooth(x, v, grid, np.ptp(x) / 30)
        a.plot(grid, line, color=INK, lw=2)
        for z in grid[1:][np.diff(np.sign(line)) != 0][:2]:
            a.plot([z, z], [a.get_ylim()[0], 0], color=PALETTE[3], lw=1, ls=":")
            a.text(z, a.get_ylim()[0], f" {z:.3g}", color=PALETTE[3], va="bottom", weight="bold")
        a.set(xlabel=c, ylabel="Shapley value")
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
