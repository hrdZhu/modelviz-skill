"""XGBoost多分类评估图

用 XGBoost 多分类 SHAP 散点图展示特征对类别判别的影响。

数据列（data/data.csv，示例为模拟数据）：Rainfall, Temperature, Elevation, Slope, forest
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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
    rng = np.random.default_rng(9)
    X = pd.DataFrame({"Rainfall": rng.uniform(300, 1500, 450), "Temperature": rng.uniform(2, 24, 450), "Elevation": rng.uniform(100, 3200, 450), "Slope": rng.uniform(0, 40, 450)})
    score = np.c_[X["Rainfall"] / 260 - 2, 6 - X["Temperature"] / 3.2, X["Elevation"] / 700] + rng.gumbel(0, .5, (450, 3))
    return X.round(1).assign(forest=np.array(["Broadleaf", "Conifer", "Shrub"])[score.argmax(1)])


def draw(data):
    X, names = data.drop(columns="forest").astype(float), sorted(data["forest"].unique())
    y = data["forest"].map({n: i for i, n in enumerate(names)})
    model = xgb.train({"objective": "multi:softprob", "num_class": len(names), "max_depth": 3, "eta": .15, "seed": 0}, xgb.DMatrix(X, y), 60)
    phi = model.predict(xgb.DMatrix(X), pred_contribs=True)[..., :-1]
    weight = np.abs(phi).mean(0)
    lead, second = weight.sum(0).argsort()[::-1][:2]
    fig, axes = canvas(f"{X.columns[lead]} drives the class boundaries", f"XGBoost SHAP dependence per class; colour = {X.columns[second].lower()}; line = local mean", (9, 5.6), nrows=2, ncols=len(names), height_ratios=[1.7, 1], sharey="row")
    x = X.iloc[:, lead].to_numpy()
    grid = np.linspace(*np.quantile(x, [.01, .99]), 80)
    for k, name in enumerate(names):
        a, b = axes[:, k]
        a.axhline(0, color=INK, lw=.9)
        dots = a.scatter(x, phi[:, k, lead], c=X.iloc[:, second], cmap=DIV.reversed(), s=13, lw=0, alpha=.85)
        a.plot(grid, smooth(x, phi[:, k, lead], grid, np.ptp(x) / 25), color=INK, lw=2)
        a.set_xlabel(X.columns[lead])
        panel(a, name)
        order = weight.sum(0).argsort()
        b.barh(range(len(order)), weight[k, order], height=.6, color=PALETTE[k])
        b.set(yticks=range(len(order)), yticklabels=X.columns[order], xlabel="Mean |SHAP|", xlim=(0, weight.max() * 1.05))
        b.tick_params(axis="y", length=0, labelcolor=INK)
    axes[0, 0].set_ylabel("SHAP value (log-odds)")
    scale_bar(fig, dots, axes[0], X.columns[second], shrink=.9)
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
