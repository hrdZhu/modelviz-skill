"""SHAP–GAM特征效应图

用 SHAP 与 GAM 曲线组合展示多个特征的平滑非线性效应。

数据列（data/data.csv，示例为模拟数据）：NDVI, Albedo, Soil heat, Humidity, Wind, Aerosol, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import SplineTransformer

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


def demo_data():
    rng = np.random.default_rng(8)
    X = rng.uniform(-1, 1, (300, 6))
    y = 3 * np.sin(2.6 * X[:, 0]) + 2.5 * X[:, 1] ** 2 - 1.8 * X[:, 2] + 1.5 * np.maximum(X[:, 3], 0) + .8 * np.cos(4 * X[:, 4]) + rng.normal(0, .4, 300)
    return pd.DataFrame(X, columns=["NDVI", "Albedo", "Soil heat", "Humidity", "Wind", "Aerosol"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=140, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 24), columns=X.columns)
    order = phi.abs().mean().sort_values(ascending=False)
    fig, axes = canvas("Smooth GAM terms summarise the Shapley values well", "Dots = Shapley values; line = penalised spline with 95% band; R² = share of the scatter explained by the spline", (9.2, 5.6), nrows=2, ncols=3, sharey=True)
    for k, (ax, c) in enumerate(zip(axes.flat, order.index)):
        x, v = X[c].to_numpy(), phi[c].to_numpy()
        basis = SplineTransformer(7).fit(x[:, None])
        B, grid = basis.transform(x[:, None]), np.linspace(x.min(), x.max(), 120)
        D = np.diff(np.eye(B.shape[1]), 2, axis=0)
        inv = np.linalg.inv(B.T @ B + .5 * D.T @ D)
        beta = inv @ B.T @ v
        resid = v - B @ beta
        G = basis.transform(grid[:, None])
        half = 1.96 * np.sqrt(resid.var() * np.einsum("ij,jk,ik->i", G, inv, G))
        ax.axhline(0, color=INK, lw=.8)
        ax.scatter(x, v, s=9, color="#B5C2CD", lw=0)
        ax.fill_between(grid, G @ beta - half, G @ beta + half, color=PALETTE[k], alpha=.3, lw=0)
        ax.plot(grid, G @ beta, color=PALETTE[k], lw=2.4)
        ax.set_xlabel(c)
        panel(ax, f"{k + 1}  {c}")
        ax.set_title(f"mean |φ| {order[c]:.2f}   R² {1 - resid.var() / v.var():.2f}", loc="right", size=8, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Shapley value")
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
