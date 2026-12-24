"""GAM偏依赖与残差分析图

用 GAM 偏依赖曲线和残差诊断面板展示非线性拟合质量。

数据列（data/data.csv，示例为模拟数据）：Temperature, Rainfall, Cover, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.metrics import r2_score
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


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(6)
    X = np.c_[rng.uniform(0, 30, 260), rng.uniform(0, 12, 260), rng.uniform(0, 1, 260)]
    y = 4 * np.sin(X[:, 0] / 6) + .06 * (X[:, 1] - 6) ** 2 * 1.4 + 2.5 * X[:, 2] + rng.normal(0, .8, 260)
    return pd.DataFrame(X, columns=["Temperature", "Rainfall", "Cover"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"].to_numpy()
    parts = [SplineTransformer(6, include_bias=False).fit(X[[c]].to_numpy()) for c in X]
    B = [s.transform(X[[c]].to_numpy()) for s, c in zip(parts, X)]
    centre = [b.mean(0) for b in B]
    Z = np.hstack([np.ones((len(y), 1)), *(b - m for b, m in zip(B, centre))])
    pen = np.eye(Z.shape[1]) * .3
    pen[0, 0] = 0
    inv = np.linalg.inv(Z.T @ Z + pen)
    beta = inv @ Z.T @ y
    fitted, edf = Z @ beta, np.trace(inv @ Z.T @ Z)
    resid = y - fitted
    s2 = (resid ** 2).sum() / (len(y) - edf)
    fig, axes = canvas("All three smooths match the partial residuals", f"Penalised spline GAM: R² = {r2_score(y, fitted):.2f}, effective df = {edf:.1f}; band = 95% confidence", (9.4, 5.6), nrows=2, ncols=3)
    start = 1
    for k, (ax, c) in enumerate(zip(axes[0], X)):
        stop = start + B[k].shape[1]
        grid = np.linspace(X[c].min(), X[c].max(), 120)
        G = parts[k].transform(grid[:, None]) - centre[k]
        f, half = G @ beta[start:stop], 1.96 * np.sqrt(s2 * np.einsum("ij,jk,ik->i", G, inv[start:stop, start:stop], G))
        ax.scatter(X[c], (B[k] - centre[k]) @ beta[start:stop] + resid, s=9, color="#B3C0CB", lw=0)
        ax.fill_between(grid, f - half, f + half, color=PALETTE[k], alpha=.25, lw=0)
        ax.plot(grid, f, color=PALETTE[k], lw=2.4)
        ax.set(xlabel=c, ylabel=f"s({c.lower()})")
        start = stop
    a, b, c = axes[1]
    a.axhline(0, color=INK, lw=.9)
    a.scatter(fitted, resid, s=10, color="#8FA2B3", lw=0)
    grid = np.linspace(*np.quantile(fitted, [.01, .99]), 60)
    a.plot(grid, smooth(fitted, resid, grid, fitted.std() / 2), color=PALETTE[3])
    a.set(xlabel="Fitted value", ylabel="Residual")
    theory, line = stats.probplot(resid / np.sqrt(s2))
    b.scatter(*theory, s=10, color="#8FA2B3", lw=0)
    b.plot(theory[0], line[1] + line[0] * theory[0], color=PALETTE[3])
    b.set(xlabel="Normal quantile", ylabel="Residual quantile")
    c.scatter(fitted, y, s=10, color="#8FA2B3", lw=0)
    c.plot([y.min(), y.max()], [y.min(), y.max()], color=PALETTE[3])
    c.set(xlabel="Fitted value", ylabel="Observed")
    for ax, text in zip(axes[1], ("Residual trend", "Normality", "Agreement")):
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
