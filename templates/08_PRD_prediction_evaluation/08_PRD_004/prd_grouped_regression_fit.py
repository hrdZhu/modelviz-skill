"""多组别回归拟合图

用分组预测-实测散点图比较训练集和验证集的回归拟合一致性。

数据列（data/data.csv，示例为模拟数据）：split, region, observed, predicted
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
    rng = np.random.default_rng(4)
    rows = []
    for split, n, s in (("Train", 170, 2.2), ("Validation", 70, 3.4)):
        y = rng.uniform(5, 50, n)
        rows += [[split, r, a, p] for r, a, p in zip(rng.choice(["Coast", "Inland"], n), y, 1.2 + .95 * y + rng.normal(0, s, n))]
    return pd.DataFrame(rows, columns=["split", "region", "observed", "predicted"]).round(2)


def draw(data):
    span = [data[["observed", "predicted"]].to_numpy().min() - 2, data[["observed", "predicted"]].to_numpy().max() + 2]
    fig, axes = canvas("Validation error stays close to training error", "Fitted line with 95% confidence band; marker shape = region; grey zone = ±20%", (8.4, 4.7), ncols=data["split"].nunique(), sharex=True, sharey=True)
    for i, (ax, (split, part)) in enumerate(zip(axes, data.groupby("split", sort=False))):
        line = np.array([0, span[1]])
        ax.fill_between(line, .8 * line, 1.2 * line, color="#EEF2F5", lw=0)
        ax.plot(line, line, color=INK, lw=1, ls="--")
        for marker, (region, block) in zip("o^", part.groupby("region")):
            ax.scatter(block["observed"], block["predicted"], marker=marker, s=30, color=PALETTE[[0, 1][i]], alpha=.7, edgecolor="white", lw=.5, label=region)
        fit = trend_band(ax, part["observed"], part["predicted"], INK)
        error = part["predicted"] - part["observed"]
        ax.text(.04, .96, f"n = {len(part)}\nR² = {r2_score(part['observed'], part['predicted']):.3f}\nRMSE = {np.sqrt((error ** 2).mean()):.2f}\ny = {fit.intercept:.2f} + {fit.slope:.2f}x", transform=ax.transAxes, va="top")
        ax.set(xlim=span, ylim=span, aspect="equal", xlabel="Observed")
        ax.legend(loc="lower right")
        panel(ax, split)
    axes[0].set_ylabel("Predicted")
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
