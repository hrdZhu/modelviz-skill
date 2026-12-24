"""XGBoost回归预测评估图

用 XGBoost 回归解释图展示双变量 ALE 或响应面的预测效应。

数据列（data/data.csv，示例为模拟数据）：warmest, coldest, rain, target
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(10)
    X = pd.DataFrame({"warmest": rng.uniform(16, 34, 700), "coldest": rng.uniform(-22, 8, 700), "rain": rng.uniform(200, 1400, 700)})
    y = 30 + .4 * (X["warmest"] - 25) - .06 * (X["warmest"] - 26) ** 2 + .5 * X["coldest"] + .045 * (X["warmest"] - 25) * (X["coldest"] + 7) + .008 * X["rain"]
    return X.round(2).assign(target=(y + rng.normal(0, .8, 700)).round(2))


def draw(data):
    X, y = data.drop(columns="target").astype(float), data["target"]
    model = xgb.train({"max_depth": 4, "eta": .08, "subsample": .8, "seed": 0}, xgb.DMatrix(X, y), 220)
    predict = lambda frame: model.predict(xgb.DMatrix(frame))
    a, b, bins = X.columns[0], X.columns[1], 12
    ea, eb = (np.quantile(X[c], np.linspace(0, 1, bins + 1)) for c in (a, b))
    ia, ib = (np.clip(np.searchsorted(e, X[c], "right") - 1, 0, bins - 1) for e, c in ((ea, a), (eb, b)))
    corner = {}
    for u in (0, 1):
        for v in (0, 1):
            corner[u, v] = predict(X.assign(**{a: ea[ia + u], b: eb[ib + v]}))
    delta = corner[1, 1] - corner[1, 0] - corner[0, 1] + corner[0, 0]
    count = np.zeros((bins, bins))
    local = np.zeros((bins, bins))
    np.add.at(count, (ia, ib), 1)
    np.add.at(local, (ia, ib), delta)
    ale = np.pad(np.cumsum(np.cumsum(local / np.maximum(count, 1), 0), 1), ((1, 0), (1, 0)))
    mid = (ale[1:, 1:] + ale[:-1, 1:] + ale[1:, :-1] + ale[:-1, :-1]) / 4
    share = count / count.sum()
    row, col = share.sum(1), share.sum(0)
    main_a = ((mid * share).sum(1) / row)[:, None]
    main_b = ((mid * share).sum(0) / col)[None]
    effect = mid - main_a - main_b + (mid * share).sum()
    limit = np.abs(effect).max()
    fig, ax = canvas("Hot summers and mild winters reinforce each other", f"Second-order accumulated local effect; XGBoost training R² = {r2_score(y, predict(X)):.2f}; crossed cells hold no data", (6.8, 5.4))
    mesh = ax.pcolormesh(ea, eb, effect.T, cmap=DIV, vmin=-limit, vmax=limit, edgecolor="white", lw=.8)
    ca, cb = (ea[1:] + ea[:-1]) / 2, (eb[1:] + eb[:-1]) / 2
    ax.contour(ca, cb, effect.T, levels=[0], colors=[INK], linewidths=1.2)
    ax.scatter(*np.array([(ca[i], cb[j]) for i, j in np.argwhere(count == 0)]).reshape(-1, 2).T, marker="x", s=22, color=MUTED, lw=1)
    ax.plot(X[a], np.full(len(X), eb[0]), "|", color=INK, ms=6, alpha=.25)
    ax.plot(np.full(len(X), ea[0]), X[b], "_", color=INK, ms=6, alpha=.25)
    ax.set(xlabel="Warmest-month temperature, °C", ylabel="Coldest-month temperature, °C")
    scale_bar(fig, mesh, ax, "Interaction effect on the target")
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
