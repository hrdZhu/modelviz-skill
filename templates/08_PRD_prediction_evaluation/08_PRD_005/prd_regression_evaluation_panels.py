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
    for name, noise, curve_ in (("Linear", 5, .010), ("Ridge", 4.4, .008), ("SVR", 3.4, .004), ("Forest", 2.9, .002), ("Boosting", 2, 0), ("Stacking", 1.7, 0)):
        x = rng.normal(40, 12, 420).clip(5, 75)
        rows.append(pd.DataFrame({"model": name, "observed": x, "predicted": x - curve_ * (x - 40) ** 2 + 1.2 * (curve_ > 0) + rng.normal(0, noise, 420)}))
    return pd.concat(rows).round(3)


def draw(data):
    models = list(data["model"].unique())
    rmse = data.assign(e=(data["predicted"] - data["observed"]) ** 2).groupby("model")["e"].mean() ** .5
    fig = canvas(f"{rmse.idxmin()} cuts the error to {rmse.min():.1f}, against {rmse.max():.1f} for {rmse.idxmax().lower()}", "Each block: joint density with marginal histograms, 1:1 line and fit, residuals below with a local trend", (10.4, 7.6), mosaic=[["x"]])[0]
    fig.axes[0].remove()
    outer = fig.add_gridspec(2, 3)
    lava = LinearSegmentedColormap.from_list("lava", ["#2B2F77", "#6B3FA0", "#C8374A", "#F28C38", "#FBE08A"])
    lim = [data[["observed", "predicted"]].min().min() - 2, data[["observed", "predicted"]].max().max() + 2]
    bins = np.linspace(*lim, 30)
    for k, m in enumerate(models):
        x, y = data.loc[data["model"] == m, ["observed", "predicted"]].to_numpy().T
        inner = outer[k // 3, k % 3].subgridspec(3, 2, height_ratios=[1, 4.4, 1.3], width_ratios=[5, 1], hspace=.02, wspace=.02)
        top, main, side, rest = (fig.add_subplot(inner[c]) for c in ((0, 0), (1, 0), (1, 1), (2, 0)))
        heat = stats.gaussian_kde([x, y])([x, y])
        order = heat.argsort()
        main.plot(lim, lim, color=INK, lw=1, ls="--")
        main.scatter(x[order], y[order], c=heat[order], cmap=lava, s=9, lw=0)
        fit = stats.linregress(x, y)
        main.plot(lim, fit.intercept + fit.slope * np.array(lim), color="#1B9AAA", lw=1.6)
        main.text(.04, .96, f"{m}\nR² {r2_score(x, y):.3f}\nRMSE {rmse[m]:.2f}\nMAE {np.abs(y - x).mean():.2f}\nn = {len(x)}", transform=main.transAxes, va="top", size=7.6, linespacing=1.25)
        main.set(xlim=lim, ylim=lim)
        main.tick_params(labelsize=7, labelbottom=False)
        for ax, v, way in ((top, x, "vertical"), (side, y, "horizontal")):
            count, _, patches = ax.hist(v, bins, orientation=way)
            for c, patch in zip(count, patches):
                patch.set_facecolor(lava(.05 + .8 * c / count.max()))
            ax.axis("off")
        top.set_xlim(lim), side.set_ylim(lim)
        rest.axhline(0, color=INK, lw=.8)
        rest.scatter(x, y - x, s=4, color="#6B3FA0", alpha=.45, lw=0)
        grid = np.linspace(*np.quantile(x, [.02, .98]), 50)
        rest.plot(grid, smooth(x, y - x, grid, 4), color="#F28C38", lw=1.7)
        rest.set(xlim=lim, ylim=(-17, 17))
        rest.tick_params(labelsize=7)
        for ax in (main, rest):
            ax.spines[:].set_visible(True)
        if k % 3 == 0:
            main.set_ylabel("Predicted", size=8.5), rest.set_ylabel("Error", size=8.5)
        if k > 2:
            rest.set_xlabel("Observed", size=8.5)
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
