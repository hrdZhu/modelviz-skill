"""SHAP重要性、依赖与交互效应图

用 SHAP 重要性、依赖散点和交互颜色编码展示特征间交互效应。

数据列（data/data.csv，示例为模拟数据）：Nitrogen, Water, Light, Salinity, Clay, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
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


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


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


def interaction(predict, X, rounds=12, seed=0):
    """Sampled pairwise Shapley interaction values (row x feature x feature)."""
    rng, X = np.random.default_rng(seed), np.asarray(X, float)
    n, p = X.shape
    out = np.zeros((n, p, p))
    for i, j in combinations(range(p), 2):
        for _ in range(rounds):
            base = X[rng.integers(0, n, n)].copy()
            order = rng.permutation([k for k in range(p) if k not in (i, j)])
            known = order[: rng.integers(0, p - 1)]
            base[:, known] = X[:, known]
            left, right, both = base.copy(), base.copy(), base.copy()
            left[:, i], right[:, j] = X[:, i], X[:, j]
            both[:, [i, j]] = X[:, [i, j]]
            out[:, i, j] += predict(both) - predict(left) - predict(right) + predict(base)
        out[:, i, j] /= rounds
        out[:, j, i] = out[:, i, j]
    return out


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(9)
    X = rng.uniform(0, 1, (320, 5))
    y = 5 * X[:, 0] * X[:, 1] + 2 * X[:, 2] - 2.4 * np.maximum(X[:, 3] - .4, 0) * (X[:, 0] > .5) + .3 * X[:, 4] + rng.normal(0, .15, 320)
    return pd.DataFrame(X, columns=["Nitrogen", "Water", "Light", "Salinity", "Clay"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=140, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 20), columns=X.columns)
    pair = np.abs(interaction(model.predict, X, 6)).mean(0)
    weight = phi.abs().mean().sort_values(ascending=False)
    fig, ax = canvas("", "Bars = mean |Shapley value|; each panel is coloured by the feature with the strongest interaction", (9.6, 5.2), mosaic="iab;icd", width_ratios=[.8, 1, 1])
    ax["i"].barh(weight.index, weight, height=.55, color="#C5D0DA")
    ax["i"].invert_yaxis()
    ax["i"].tick_params(axis="y", length=0, labelcolor=INK)
    ax["i"].set_xlabel("Mean |Shapley value|")
    for key, c in zip("abcd", weight.index):
        a, j = ax[key], X.columns.get_loc(c)
        mate = X.columns[pair[j].argmax()]
        high = X[mate] > X[mate].median()
        dots = a.scatter(X[c], phi[c], c=X[mate], cmap=DIV, s=12, lw=0, alpha=.9)
        grid = np.linspace(X[c].min(), X[c].max(), 50)
        for part, color in ((high, "#1B4F86"), (~high, "#9E3322")):
            a.plot(grid, smooth(X[c][part], phi[c][part], grid, .08), color="white", lw=4)
            a.plot(grid, smooth(X[c][part], phi[c][part], grid, .08), color=color, lw=2)
        a.axhline(0, color=INK, lw=.8)
        a.set(xlabel=c, ylabel="Shapley value")
        panel(a, f"{c} × {mate.lower()}")
        scale_bar(fig, dots, a, mate, shrink=.8)
    i, j = np.unravel_index(pair.argmax(), pair.shape)
    fig.texts[0].set_text(f"The effect of {X.columns[i].lower()} depends on {X.columns[j].lower()}")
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
