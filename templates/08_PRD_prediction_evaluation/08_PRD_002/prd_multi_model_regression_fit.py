"""多模型回归拟合对比图

用多面板预测-实测散点图比较多个回归模型拟合效果。

数据列（data/data.csv，示例为模拟数据）：split, observed, Ridge, KNN, SVR, Forest, Boosting, MLP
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
from sklearn.linear_model import Ridge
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    rng = np.random.default_rng(2)
    n = 520
    y = rng.normal(48, 15, n).clip(5, 95)
    out = {"split": np.where(np.arange(n) < 380, "Train", "Test"), "observed": y}
    test = np.arange(n) >= 380
    for k, (name, noise, bend) in enumerate((("Ridge", 7, .5), ("KNN", 6, .4), ("SVR", 4.8, .22), ("Forest", 3.9, .15), ("Boosting", 2.8, .06), ("MLP", 3.4, .1))):
        out[name] = y + bend * (48 - y) + rng.normal(0, noise, n) * (1 + .45 * test)
    return pd.DataFrame(out).round(2)


def draw(data):
    models = list(data.columns[2:])
    held = data[data["split"] == "Test"]
    score = {m: r2_score(held["observed"], held[m]) for m in models}
    models.sort(key=score.get, reverse=True)
    fig, axes = canvas(f"{models[0]} tracks the observations most closely (test R² = {score[models[0]]:.2f})", "Grey-to-colour = training density, orange = test samples; band = 95% prediction interval, dashed = 1:1", (9.8, 7.2), nrows=2, ncols=3, sharex=True, sharey=True, gridspec_kw={"wspace": .02, "hspace": .02})
    sea = LinearSegmentedColormap.from_list("sea", ["#BFD9E8", "#4FA3B8", "#1F5F8B", "#2B2F77"])
    train, lim = data[data["split"] == "Train"], [data.iloc[:, 1:].min().min() - 3, data.iloc[:, 1:].max().max() + 3]
    for k, (ax, m) in enumerate(zip(axes.flat, models)):
        x, y = train["observed"].to_numpy(), train[m].to_numpy()
        heat = stats.gaussian_kde([x, y])([x, y])
        order = heat.argsort()
        ax.plot(lim, lim, color=INK, lw=1, ls="--", zorder=1)
        fit, grid = stats.linregress(x, y), np.linspace(*lim, 60)
        half = 1.96 * np.std(y - fit.intercept - fit.slope * x)
        ax.fill_between(grid, fit.intercept + fit.slope * grid - half, fit.intercept + fit.slope * grid + half, color="#4FA3B8", alpha=.14, lw=0)
        ax.scatter(x[order], y[order], c=heat[order], cmap=sea, s=13, lw=0, label="Train")
        ax.scatter(held["observed"], held[m], s=15, color="#F08A24", edgecolor="white", lw=.35, marker="D", alpha=.9, label="Test")
        ax.plot(grid, fit.intercept + fit.slope * grid, color="#C8374A", lw=1.7)
        lines = [f"{s:<5} R² {r2_score(q['observed'], q[m]):.2f}  RMSE {np.sqrt(((q['observed'] - q[m]) ** 2).mean()):.1f}" for s, q in (("Train", train), ("Test", held))]
        ax.text(.97, .04, "\n".join(lines) + f"\ny = {fit.slope:.2f}x + {fit.intercept:.1f}", transform=ax.transAxes, ha="right", va="bottom", size=7.8, bbox={"fc": "white", "ec": "#C9D2DA", "lw": .7, "alpha": .9, "pad": 3})
        ax.text(.04, .95, f"{k + 1}  {m}", transform=ax.transAxes, va="top", weight="bold", size=10)
        ax.set(xlim=lim, ylim=lim)
        ax.spines[:].set_visible(True)
        inset = ax.inset_axes([.05, .6, .27, .2])
        inset.hist(held[m] - held["observed"], 14, color="#F08A24", alpha=.8)
        inset.axvline(0, color=INK, lw=.8)
        inset.set(yticks=[], facecolor="none")
        inset.tick_params(labelsize=6, length=2)
    axes[0, 0].legend(loc="center right", handletextpad=.2, borderpad=0)
    fig.supxlabel("Observed", size=9.5)
    fig.supylabel("Predicted", size=9.5)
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
