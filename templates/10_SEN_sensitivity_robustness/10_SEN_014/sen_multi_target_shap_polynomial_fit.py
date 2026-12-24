"""多目标SHAP多项式拟合图

用多目标 SHAP 多项式拟合图展示不同目标下特征效应曲线和拟合优度。

数据列（data/data.csv，示例为模拟数据）：Cement, %, Age, d, Fibre, %, Fly ash, %, target:Strength, target:Toughness, target:Cost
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
    rng = np.random.default_rng(14)
    X = rng.uniform(0, 1, (260, 4)) * [100, 40, 12, 8]
    u = X / [100, 40, 12, 8]
    e = rng.normal(0, .25, (3, 260))
    return pd.DataFrame(X, columns=["Cement, %", "Age, d", "Fibre, %", "Fly ash, %"]).assign(**{"target:Strength": 5 * u[:, 0] - 3 * u[:, 0] ** 2 + 2 * np.sqrt(u[:, 1]) + e[0], "target:Toughness": 1.2 * u[:, 0] + 6 * u[:, 2] * (1 - .6 * u[:, 2]) + e[1], "target:Cost": 3 * u[:, 0] + 2.4 * u[:, 2] ** 2 - .8 * u[:, 3] + e[2]}).round(4)


def draw(data):
    targets = [c for c in data if c.startswith("target:")]
    X = data.drop(columns=targets)
    fig, axes = canvas("Fibre raises toughness and cost along different curves", "Shapley values with a polynomial chosen by BIC (degree 1 to 4); R² = fit of the curve to the values", (10, 6.6), nrows=len(targets), ncols=X.shape[1], sharex="col", sharey="row")
    for r, target in enumerate(targets):
        model = GradientBoostingRegressor(n_estimators=120, random_state=0).fit(X.to_numpy(), data[target])
        phi = shapley(model.predict, X, 20)
        for c, name in enumerate(X):
            ax, x, v = axes[r, c], X[name].to_numpy(), phi[:, c]
            z = (x - x.mean()) / x.std()
            fits = [np.polyfit(z, v, d) for d in range(1, 5)]
            bic = [len(v) * np.log(((v - np.polyval(f, z)) ** 2).mean()) + (len(f) + 1) * np.log(len(v)) for f in fits]
            best = fits[int(np.argmin(bic))]
            grid = np.linspace(z.min(), z.max(), 100)
            ax.axhline(0, color=INK, lw=.7)
            ax.scatter(x, v, s=9, color=PALETTE[r], alpha=.35, lw=0)
            ax.plot(grid * x.std() + x.mean(), np.polyval(best, grid), color=INK, lw=1.9)
            r2 = 1 - ((v - np.polyval(best, z)) ** 2).sum() / ((v - v.mean()) ** 2).sum()
            ax.set_title(f"degree {len(best) - 1}, R² = {r2:.2f}", loc="right", size=8, color=MUTED)
            if r == len(targets) - 1:
                ax.set_xlabel(name)
        axes[r, 0].set_ylabel(f"{target[7:]}\nShapley value", weight="bold")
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
