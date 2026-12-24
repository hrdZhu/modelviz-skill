"""探索性数据分析总览图

一页汇总缺失、分布、相关与目标关系，用于建模前检查。

数据列（data/data.csv，示例为模拟数据）：Age, BMI, Glucose, Insulin, Pressure, Lipid, Risk
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(size=(160, 6)), columns=["Age", "BMI", "Glucose", "Insulin", "Pressure", "Lipid"])
    frame["Glucose"] += .8 * frame["Insulin"]
    frame["Lipid"] = np.exp(.6 * frame["Lipid"])
    frame["Risk"] = .9 * frame["Glucose"] + .5 * frame["BMI"] + .3 * frame["Age"] + rng.normal(0, .7, 160)
    for name, share in (("Insulin", .22), ("Lipid", .08), ("BMI", .03)):
        frame.loc[rng.random(160) < share, name] = np.nan
    return frame.round(3)


def draw(data):
    target, X = data.columns[-1], data.iloc[:, :-1]
    link = X.apply(lambda c: c.corr(data[target], method="spearman"))
    order = link.abs().sort_values(ascending=False).index
    fig, ax = canvas(f"{order[0]} relates most to {target.lower()}; {X.isna().mean().idxmax()} has the most gaps", f"{data.shape[0]} records, {X.shape[1]} predictors", (9.2, 5.6), mosaic="mmdd;ccll", height_ratios=[1, 1.15])
    ax["m"].imshow(X[order].isna().T, aspect="auto", cmap=ListedColormap(["#E6ECF1", PALETTE[3]]), interpolation="nearest")
    ax["m"].set(yticks=range(len(order)), yticklabels=[f"{c}  {X[c].isna().mean():.0%}" for c in order], xlabel="Record")
    panel(ax["m"], "a  Missing values (red)")
    z = (X[order] - X.mean()) / X.std()
    grid = np.linspace(-3.5, 4.5, 200)
    for i, c in enumerate(order):
        d = stats.gaussian_kde(z[c].dropna())(grid)
        base = len(order) - 1 - i
        ax["d"].fill_between(grid, base, base + .85 * d / d.max(), color=PALETTE[0], alpha=.35, lw=0)
        ax["d"].plot(grid, base + .85 * d / d.max(), color=PALETTE[0], lw=1)
        ax["d"].text(4.5, base + .15, f"skew {z[c].skew():+.1f}", ha="right", size=8, color=PALETTE[3] if abs(z[c].skew()) > 1 else MUTED)
    ax["d"].set(yticks=np.arange(len(order)), yticklabels=order[::-1], xlabel="Standardised value")
    panel(ax["d"], "b  Distributions")
    corr = data[[*order, target]].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, bool))
    ax["c"].imshow(np.ma.masked_array(corr, mask), cmap=DIV, vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(corr.to_numpy()):
        if i > j:
            ax["c"].text(j, i, f"{v:.1f}", ha="center", va="center", size=8, color=ink_on(DIV(v / 2 + .5)))
    ax["c"].set(xticks=range(len(corr) - 1), yticks=range(1, len(corr)), xticklabels=corr.columns[:-1], yticklabels=corr.columns[1:])
    ax["c"].tick_params(axis="x", rotation=35, labelsize=8)
    bare(ax["c"])
    panel(ax["c"], "c  Spearman correlation")
    y = np.arange(len(order))
    ax["l"].hlines(y, 0, link[order], color=np.where(link[order] > 0, PALETTE[0], PALETTE[3]), lw=3)
    ax["l"].scatter(link[order], y, s=80, color=np.where(link[order] > 0, PALETTE[0], PALETTE[3]), zorder=3)
    ax["l"].axvline(0, color=INK, lw=.8)
    ax["l"].set(yticks=y, yticklabels=order, ylim=(len(y) - .5, -.5), xlabel=f"Spearman ρ with {target.lower()}")
    panel(ax["l"], "d  Link to the target")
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
