"""SHAP组合分析图

用 SHAP 重要性、热图、饼图和箱线图组合展示特征贡献与分组差异。

数据列（data/data.csv，示例为模拟数据）：group, Rain, Temp, Slope, NDVI, Soil, Road, Pop, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import GradientBoostingRegressor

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


def demo_data():
    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.normal(size=(160, 7)), columns=["Rain", "Temp", "Slope", "NDVI", "Soil", "Road", "Pop"])
    X["target"] = 2 * X["Rain"] + 1.4 * np.sin(2 * X["Temp"]) - X["Slope"] + .5 * X["NDVI"] ** 2 + rng.normal(0, .3, 160)
    X.insert(0, "group", rng.choice(["Plain", "Hill", "Plateau"], 160))
    return X.round(3)


def draw(data):
    X, y = data.drop(columns=["group", "target"]), data["target"]
    model = GradientBoostingRegressor(random_state=0).fit(X.to_numpy(), y)
    value = shapley(model.predict, X)
    size = np.abs(value).mean(0)
    order = size.argsort()[::-1]
    column = value.sum(1).argsort()
    fig, ax = canvas("Rainfall and temperature drive the prediction",
                     "Sampled Shapley values from gradient boosting; samples ordered by predicted value", (8.8, 5.2),
                     mosaic="fff..;hhhb.;hhhbg", height_ratios=[.6, 1, 1.2], width_ratios=[1, 1, 1, .8, .8])
    ax["f"].fill_between(range(len(X)), model.predict(X.to_numpy())[column], color=MUTED, alpha=.35, lw=0)
    ax["f"].set(xlim=(0, len(X)), xticks=[], ylabel="f(x)")
    limit = np.quantile(np.abs(value), .98)
    mesh = ax["h"].imshow(value[column][:, order].T, aspect="auto", cmap=DIV, vmin=-limit, vmax=limit, interpolation="nearest")
    ax["h"].set(yticks=range(len(order)), yticklabels=X.columns[order], xlabel="Samples")
    scale_bar(fig, mesh, ax["h"], "Shapley value", location="bottom", shrink=.5)
    ax["b"].barh(range(len(order)), size[order], height=.6, color=PALETTE[0])
    ax["b"].set(ylim=(len(order) - .5, -.5), yticks=[], xlabel="Mean |value|")
    lead = value[:, order[0]]
    groups = data["group"].unique()
    boxes = ax["g"].boxplot([lead[data["group"] == g] for g in groups], widths=.5, patch_artist=True, showfliers=False,
                            medianprops={"color": INK})
    for k, box in enumerate(boxes["boxes"]):
        box.set(facecolor=PALETTE[k], alpha=.55, lw=0)
    ax["g"].set_xticks(range(1, len(groups) + 1), groups, size=8)
    ax["g"].axhline(0, color=MUTED, lw=.8)
    panel(ax["g"], f"{X.columns[order[0]]} by group")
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
