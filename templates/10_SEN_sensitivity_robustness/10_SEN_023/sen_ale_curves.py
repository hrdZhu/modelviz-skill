"""一维累积局部效应图 ALE

用 ALE 曲线展示特征相关情形下各特征的无偏主效应。

数据列（data/data.csv，示例为模拟数据）：Income, Spending, Distance, Noise, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(17)
    a = rng.normal(size=500)
    X = np.c_[a, .92 * a + .4 * rng.normal(size=500), rng.uniform(-2, 2, 500), rng.normal(size=500)]
    y = 2 * X[:, 0] - .8 * X[:, 1] + 1.2 * np.sin(2 * X[:, 2]) + .15 * X[:, 3] + rng.normal(0, .3, 500)
    return pd.DataFrame(X, columns=["Income", "Spending", "Distance", "Noise"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=250, random_state=0).fit(X.to_numpy(), y)
    fig, axes = canvas("Correlated features keep separate effects under ALE", "Blue = accumulated local effect with 95% bootstrap band; grey dashed = partial dependence for comparison", (8.4, 6), nrows=2, ncols=2, sharey=True)
    rng = np.random.default_rng(0)
    for ax, name in zip(axes.flat, X):
        j, x = X.columns.get_loc(name), X[name].to_numpy()
        edge = np.unique(np.quantile(x, np.linspace(0, 1, 25)))
        slot = np.clip(np.searchsorted(edge, x, "left") - 1, 0, len(edge) - 2)
        low, high = X.to_numpy().copy(), X.to_numpy().copy()
        low[:, j], high[:, j] = edge[slot], edge[slot + 1]
        step = model.predict(high) - model.predict(low)

        def ale(i):
            n = np.bincount(slot[i], minlength=len(edge) - 1)
            f = np.r_[0, np.cumsum(np.bincount(slot[i], step[i], len(edge) - 1) / np.maximum(n, 1))]
            return f - ((f[1:] + f[:-1]) / 2 * n).sum() / n.sum()

        band = np.quantile([ale(rng.integers(0, len(x), len(x))) for _ in range(100)], [.025, .975], axis=0)
        Z = np.repeat(X.to_numpy()[None, :120], len(edge), 0)
        Z[:, :, j] = edge[:, None]
        pdp = model.predict(Z.reshape(-1, X.shape[1])).reshape(len(edge), -1).mean(1)
        main = ale(np.arange(len(x)))
        ax.axhline(0, color=INK, lw=.8)
        ax.fill_between(edge, *band, color=PALETTE[0], alpha=.2, lw=0)
        ax.plot(edge, main, color=PALETTE[0], lw=2.3)
        ax.plot(edge, pdp - np.average(pdp), color="#98A5B1", lw=1.5, ls="--")
        ax.plot(x, np.zeros(len(x)), "|", color=INK, ms=5, alpha=.25, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_xlabel(name)
        panel(ax, f"{name}  range {np.ptp(main):.1f}")
    for ax in axes[:, 0]:
        ax.set_ylabel("Effect on prediction")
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
