"""RF变量重要性与相关性分析组合图

用随机森林变量重要性、SHAP和相关性矩阵组合展示驱动因子分析结果。

数据列（data/data.csv，示例为模拟数据）：Temp, Rain, NDVI, Slope, Clay, SOC, Road, Pop, target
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(220, 8)), columns=["Temp", "Rain", "NDVI", "Slope", "Clay", "SOC", "Road", "Pop"])
    X["Rain"] += .6 * X["Temp"]
    X["SOC"] += .8 * X["NDVI"]
    X["target"] = 1.8 * X["Temp"] - 1.2 * X["NDVI"] + X["Rain"] * X["Slope"] * .5 + .5 * X["SOC"] + rng.normal(0, .6, 220)
    return X.round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = RandomForestRegressor(200, oob_score=True, random_state=0).fit(X.to_numpy(), y)
    gain = permutation_importance(model, X.to_numpy(), y, n_repeats=8, random_state=0)
    order = gain.importances_mean.argsort()[::-1]
    names, value = X.columns[order], shapley(model.predict, X, 10)[:, order]
    corr = X[names].corr().to_numpy()
    n = len(names)
    fig, ax = canvas(f"{names[0]} dominates the random forest", f"Out-of-bag R² = {model.oob_score_:.2f}; permutation importance, Shapley values and collinearity", (9.4, 5),
                     mosaic="ipc", width_ratios=[1, 1.4, 1.5])
    ypos = np.arange(n)
    ax["i"].barh(ypos, gain.importances_mean[order], xerr=gain.importances_std[order], height=.6, color=PALETTE[0], error_kw={"ecolor": INK, "lw": 1})
    ax["i"].set(yticks=ypos, yticklabels=names, xlabel="Drop in R² when permuted")
    panel(ax["i"], "a  Importance")
    for j in range(n):
        level = stats.rankdata(X[names[j]]) / len(X)
        dots = ax["p"].scatter(value[:, j], j - swarm(value[:, j], 40, .34), c=level, cmap=DIV.reversed(), s=8, lw=0)
    ax["p"].axvline(0, color=INK, lw=.8)
    ax["p"].set(yticks=[], xlabel="Shapley value")
    panel(ax["p"], "b  Effect of each sample")
    scale_bar(fig, dots, ax["p"], "Feature value (percentile)", location="bottom", shrink=.6)
    for i in range(n):
        for j in range(i):
            v = corr[i, j]
            ax["c"].scatter(j, i, s=60 + 300 * abs(v), color=DIV(v / 2 + .5), marker="s")
            if abs(v) > .3:
                ax["c"].text(j, i, f"{v:.1f}", ha="center", va="center", size=7.5, color=ink_on(DIV(v / 2 + .5)))
        ax["c"].text(i, i, names[i], ha="center", va="center", size=8.5, weight="bold")
    ax["c"].set(xlim=(-.6, n - .3), xticks=[], yticks=[])
    bare(ax["c"])
    panel(ax["c"], "c  Correlation among drivers")
    for a in ax.values():
        a.set_ylim(n - .5, -.5)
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
