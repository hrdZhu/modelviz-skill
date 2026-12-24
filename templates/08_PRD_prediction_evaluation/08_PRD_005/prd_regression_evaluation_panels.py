"""回归预测评估多面板图

用多面板预测散点、残差和边缘分布综合评估多个回归模型。

数据列（data/data.csv，示例为模拟数据）：model, observed, predicted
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
    rng = np.random.default_rng(5)
    rows = []
    for m, s, bend in (("Linear", 5, .012), ("Forest", 3.4, .003), ("Boosting", 2.4, 0)):
        y = rng.normal(40, 13, 160).clip(5, 80)
        rows += [[m, a, p] for a, p in zip(y, y - bend * (y - 40) ** 2 + rng.normal(0, s, 160))]
    return pd.DataFrame(rows, columns=["model", "observed", "predicted"]).round(2)


def draw(data):
    models, k = data["model"].unique(), data["model"].nunique()
    data = data.assign(error=data["predicted"] - data["observed"])
    lim, elim = (data["observed"].min() - 3, data["observed"].max() + 3), data["error"].abs().max() * 1.05
    fig, axes = canvas("Boosting removes the curvature left by the linear model", "Top: predicted versus observed; middle: residual trend; bottom: error distribution", (8.8, 6.6), nrows=3, ncols=k, height_ratios=[1.6, 1, .7], sharey="row")
    for j, name in enumerate(models):
        part, color = data[data["model"] == name], PALETTE[j]
        a, b, c = axes[:, j]
        a.plot(lim, lim, color=INK, lw=1, ls="--")
        a.scatter(part["observed"], part["predicted"], s=14, color=color, alpha=.6, lw=0)
        a.text(.05, .95, f"R² = {r2_score(part['observed'], part['predicted']):.3f}\nMAE = {part['error'].abs().mean():.2f}", transform=a.transAxes, va="top")
        a.set(xlim=lim)
        panel(a, name)
        order = np.sort(part["observed"])
        b.axhline(0, color=INK, lw=.9)
        b.scatter(part["observed"], part["error"], s=10, color=color, alpha=.45, lw=0)
        b.plot(order, smooth(part["observed"], part["error"], order, 6), color=INK, lw=2)
        b.set(xlim=lim, ylim=(-elim, elim), xlabel="Observed")
        grid = np.linspace(-elim, elim, 200)
        c.fill_between(grid, stats.gaussian_kde(part["error"])(grid), color=color, alpha=.4, lw=0)
        c.axvline(part["error"].mean(), color=color, lw=1.6)
        c.axvline(0, color=INK, lw=.9)
        c.text(.98, .85, f"bias {part['error'].mean():+.2f}\ns.d. {part['error'].std():.2f}", transform=c.transAxes, ha="right", va="top", size=8)
        c.set(yticks=[], xlabel="Error", xlim=(-elim, elim))
        c.spines["left"].set_visible(False)
    axes[0, 0].set_ylabel("Predicted")
    axes[1, 0].set_ylabel("Residual")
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
