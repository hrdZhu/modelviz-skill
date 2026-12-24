"""偏回归图 Added Variable

剔除其他自变量影响后展示每个变量与因变量的净关系。

数据列（data/data.csv，示例为模拟数据）：Hours studied, Attendance, Screen time, Sleep, score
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def trend_band(ax, x, y, color, level=0.95):
    """Least-squares line with its confidence band; returns the scipy fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fit, grid = stats.linregress(x, y), np.linspace(x.min(), x.max(), 80)
    centre = fit.intercept + fit.slope * grid
    resid = y - fit.intercept - fit.slope * x
    sigma = np.sqrt((resid ** 2).sum() / (len(x) - 2))
    half = stats.t.ppf((1 + level) / 2, len(x) - 2) * sigma * np.sqrt(
        1 / len(x) + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    ax.fill_between(grid, centre - half, centre + half, color=color, alpha=0.16, lw=0)
    ax.plot(grid, centre, color=color)
    return fit


def demo_data():
    rng = np.random.default_rng(30)
    X = rng.normal(size=(110, 4))
    X[:, 1] = .7 * X[:, 0] + .7 * X[:, 1]
    y = 60 + 5 * X[:, 0] + .3 * X[:, 1] - 3.5 * X[:, 2] + 2 * X[:, 3] + rng.normal(0, 4, 110)
    return pd.DataFrame({"Hours studied": 12 + 4 * X[:, 0], "Attendance": 80 + 8 * X[:, 1], "Screen time": 5 + 1.5 * X[:, 2], "Sleep": 7 + X[:, 3], "score": y}).round(2)


def draw(data):
    X, y = data.drop(columns="score"), data["score"].to_numpy()
    fig, axes = canvas("Attendance adds nothing once study hours are held fixed", "Both axes are residuals after removing the other predictors, so each slope equals the multiple-regression coefficient", (7.6, 6), nrows=2, ncols=2, sharey=True)
    for ax, name in zip(axes.flat, X):
        Z = np.c_[np.ones(len(y)), X.drop(columns=name)]
        off = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        ex, ey = off(X[name].to_numpy()), off(y)
        slope = (ex @ ey) / (ex @ ex)
        dof = len(y) - X.shape[1] - 1
        t = slope / np.sqrt(((ey - slope * ex) ** 2).sum() / dof / (ex @ ex))
        p = 2 * stats.t.sf(abs(t), dof)
        color = PALETTE[0] if p < .05 else "#98A5B1"
        ax.axhline(0, color=HAIR, lw=1)
        ax.scatter(ex, ey, s=22, color=color, alpha=.6, lw=0)
        trend_band(ax, ex, ey, color)
        ax.set_xlabel(f"{name} | others")
        panel(ax, name)
        ax.set_title(f"b = {slope:.2f}, t = {t:.1f}{stars(p) or ' n.s.'}", loc="right", size=8.5, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score | others")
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
