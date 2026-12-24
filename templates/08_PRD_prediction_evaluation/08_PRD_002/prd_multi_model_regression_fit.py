"""多模型回归拟合对比图

用多面板预测-实测散点图比较多个回归模型拟合效果。

数据列（data/data.csv，示例为模拟数据）：observed, Ridge, KNN, SVR, Forest, Boosting, MLP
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


def demo_data():
    rng = np.random.default_rng(2)
    y = rng.gamma(5, 6, 200)
    return pd.DataFrame({"observed": y} | {n: a + b * y + rng.normal(0, s, 200) for n, a, b, s in
                        (("Ridge", 8, .68, 6), ("KNN", 5, .8, 6.4), ("SVR", 3, .88, 4.6), ("Forest", 2, .93, 3.6), ("Boosting", 1, .97, 2.7), ("MLP", -1, 1.02, 4))}).round(2)


def draw(data):
    y, models = data["observed"], data.columns[1:]
    rmse = ((data[models].sub(y, axis=0)) ** 2).mean() ** .5
    order = rmse.sort_values().index
    top = data.to_numpy().max() * 1.03
    fig, axes = canvas(f"{order[0]} tracks the observations most closely", "Panels sorted by RMSE; colour = local point density; orange = fitted line, dashed = 1:1", (8.4, 5.9), nrows=2, ncols=3, sharex=True, sharey=True)
    for k, (ax, name) in enumerate(zip(axes.flat, order)):
        z = stats.gaussian_kde([y, data[name]])([y, data[name]])
        s = z.argsort()
        ax.plot([0, top], [0, top], color=INK, lw=1, ls="--")
        ax.scatter(y.iloc[s], data[name].iloc[s], c=z[s], cmap=SEQ, vmin=-z.max() * .25, s=15, lw=0)
        fit = stats.linregress(y, data[name])
        ax.plot([0, top], [fit.intercept, fit.intercept + fit.slope * top], color=PALETTE[1])
        ax.text(.05, .95, f"R² = {r2_score(y, data[name]):.3f}\nRMSE = {rmse[name]:.2f}\nslope = {fit.slope:.2f}", transform=ax.transAxes, va="top", size=8)
        ax.set(xlim=(0, top), ylim=(0, top), aspect="equal")
        panel(ax, f"{k + 1}  {name}")
    fig.supxlabel("Observed", size=9)
    fig.supylabel("Predicted", size=9)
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
