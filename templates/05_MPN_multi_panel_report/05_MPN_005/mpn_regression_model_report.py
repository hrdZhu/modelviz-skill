"""回归模型综合报告图

在一页内展示拟合、残差、误差分布和模型比较。

数据列（data/data.csv，示例为模拟数据）：observed, Linear, SVR, Boosting
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.svm import SVR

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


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
    x = rng.uniform(5, 60, 180)
    return pd.DataFrame({"observed": x, "Linear": 6 + .78 * x + rng.normal(0, 6, 180), "SVR": 2 + .92 * x + rng.normal(0, 4.4, 180),
                         "Boosting": .8 + .97 * x + rng.normal(0, 2.8, 180)}).round(2)


def draw(data):
    y, models = data["observed"], data.columns[1:]
    score = pd.DataFrame({m: [r2_score(y, data[m]), np.sqrt(((data[m] - y) ** 2).mean()), (data[m] - y).abs().mean()] for m in models}, index=["R²", "RMSE", "MAE"])
    best = score.loc["RMSE"].idxmin()
    fig, ax = canvas(f"{best} predicts best: R² = {score[best]['R²']:.2f}", "Observed versus predicted, residual pattern, error distribution and score comparison", (9.2, 5.6), mosaic="ffr;ffe;123", height_ratios=[1, 1, .8])
    error = data[best] - y
    span = [min(y.min(), data[best].min()), max(y.max(), data[best].max())]
    ax["f"].plot(span, span, color=INK, lw=1, ls="--")
    dots = ax["f"].scatter(y, data[best], c=error.abs(), cmap=SEQ, s=26, edgecolor="white", lw=.4)
    trend_band(ax["f"], y, data[best], PALETTE[3])
    scale_bar(fig, dots, ax["f"], "|error|")
    ax["f"].set(xlabel="Observed", ylabel="Predicted")
    panel(ax["f"], f"a  {best}")
    ax["r"].axhline(0, color=INK, lw=1)
    ax["r"].scatter(data[best], error, s=12, color=PALETTE[0], alpha=.6, lw=0)
    order = np.argsort(data[best])
    ax["r"].plot(data[best].iloc[order], smooth(data[best], error, data[best].iloc[order], 7), color=PALETTE[1])
    ax["r"].set(xlabel="Predicted", ylabel="Residual")
    panel(ax["r"], "b  Residuals")
    for i, m in enumerate(models):
        ax["e"].ecdf((data[m] - y).abs(), color=PALETTE[2] if m == best else [MUTED, PALETTE[1], PALETTE[4]][i], lw=2.4 if m == best else 1.4, label=m)
    ax["e"].set(xlabel="Absolute error", ylabel="Share of samples")
    ax["e"].legend(loc="lower right")
    panel(ax["e"], "c  Error distribution")
    for key, metric in zip("123", score.index):
        ax[key].barh(models, score.loc[metric], height=.6, color=[PALETTE[2] if m == best else "#C3CDD6" for m in models])
        for k, v in enumerate(score.loc[metric]):
            ax[key].text(v * 1.02, k, f"{v:.2f}", va="center", size=8)
        ax[key].set(xticks=[], xlim=(0, score.loc[metric].max() * 1.2))
        bare(ax[key])
        panel(ax[key], metric)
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
