"""SHAP依赖、分布与阈值效应图

用 SHAP 依赖曲线、分布和阈值标注识别关键特征的响应拐点。

数据列（data/data.csv，示例为模拟数据）：Rainfall, mm, Temperature, °C, Canopy cover, %, Slope, °, target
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
    rng = np.random.default_rng(7)
    X = np.c_[rng.gamma(4, 90, 360), rng.normal(18, 6, 360), rng.beta(2, 3, 360) * 100, rng.gamma(2, 6, 360)]
    y = 5 * np.tanh((X[:, 0] - 330) / 90) - .035 * (X[:, 1] - 17) ** 2 + 3 / (1 + np.exp(-(X[:, 2] - 42) / 5)) - .1 * X[:, 3] + rng.normal(0, .6, 360)
    return pd.DataFrame(X, columns=["Rainfall, mm", "Temperature, °C", "Canopy cover, %", "Slope, °"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=140, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 24), columns=X.columns)
    fig, axes = canvas("Rainfall turns from limiting to beneficial at a clear threshold", "Dependence curves with 95% bootstrap band; dotted lines = sign change of the effect; grey bars = data distribution", (8.8, 6.4), nrows=2, ncols=2)
    rng = np.random.default_rng(0)
    for k, (ax, c) in enumerate(zip(axes.flat, phi.abs().mean().sort_values(ascending=False).index)):
        x, v = X[c].to_numpy(), phi[c].to_numpy()
        grid = np.linspace(*np.quantile(x, [.01, .99]), 90)
        fit = lambda i: smooth(x[i], v[i], grid, np.ptp(grid) / 22)
        line = fit(np.arange(len(x)))
        band = np.quantile([fit(rng.integers(0, len(x), len(x))) for _ in range(60)], [.025, .975], axis=0)
        low, high = v.min(), v.max()
        ax.set_ylim(low - .42 * (high - low), high + .08 * (high - low))
        count, edge = np.histogram(x, 30)
        ax.bar(edge[:-1], count / count.max() * .3 * (high - low), width=np.diff(edge) * .9, align="edge", bottom=ax.get_ylim()[0], color="#DCE3E9", lw=0)
        ax.axhline(0, color=INK, lw=.9)
        ax.scatter(x, v, s=9, color=PALETTE[k], alpha=.35, lw=0)
        ax.fill_between(grid, *band, color=PALETTE[k], alpha=.3, lw=0)
        ax.plot(grid, line, color=PALETTE[k], lw=2.4)
        for z in grid[1:][np.diff(np.sign(line)) != 0][:3]:
            ax.axvline(z, color=INK, lw=1, ls=":")
            ax.text(z, high, f" {z:.3g}", weight="bold", va="center")
        ax.set(xlabel=c, ylabel="Shapley value", xlim=np.quantile(x, [0, .995]))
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
