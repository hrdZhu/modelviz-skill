"""SHAP交互特征网络图

用网络图展示 SHAP 交互作用中变量之间的连接强度和方向。

数据列（data/data.csv，示例为模拟数据）：Rain, Heat, Nitrogen, Clay, Slope, Light, Wind, pH, NDVI, Road, River, Night, GDP, Pop, Relief, Aspect, Soil C, Humid, Frost, Urban, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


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


def demo_data():
    rng = np.random.default_rng(11)
    names = ["Rain", "Heat", "Nitrogen", "Clay", "Slope", "Light", "Wind", "pH", "NDVI", "Road", "River", "Night", "GDP", "Pop", "Relief", "Aspect", "Soil C", "Humid", "Frost", "Urban"]
    X = rng.normal(size=(900, 20))
    W = np.triu(rng.normal(0, .3, (20, 20)) * (rng.random((20, 20)) < .75), 1)
    for (a, b), w in {(0, 2): 1.0, (1, 5): -.9, (0, 13): .7, (8, 16): .75, (4, 11): -.95, (6, 17): .6, (9, 19): .65, (3, 12): -.55}.items():
        W[a, b] = w
    y = X @ rng.uniform(.1, 1.3, 20) + np.einsum("ij,jk,ik->i", X, W, X) + rng.normal(0, .4, 900)
    return pd.DataFrame(X, columns=names).assign(target=y).round(3)


def draw(data):
    names = [c for c in data if c != "target"]
    n, Z = len(names), StandardScaler().fit_transform(data[names])
    pairs = np.array(list(combinations(range(n), 2)))
    product = Z[:, pairs[:, 0]] * Z[:, pairs[:, 1]]
    beta = Ridge(1.0).fit(np.hstack([Z, product]), data["target"]).coef_  # exact Shapley interactions of this model
    main, link = np.abs(beta[:n] * Z).mean(0), np.abs(beta[n:] * product).mean(0) * np.sign(beta[n:])
    best = pairs[np.abs(link).argmax()]
    fig, ax = canvas(f"{names[best[0]]} × {names[best[1]].lower()} is the strongest interaction", f"All {len(pairs)} pairwise effects; node area and colour = main effect, line width and colour = interaction", (8.4, 7.2))
    glow = LinearSegmentedColormap.from_list("glow", ["#1E5AA8", "#8FB8DE", "#ECEFF2", "#F3A488", "#C6304A"])
    node = LinearSegmentedColormap.from_list("node", ["#FCE8A6", "#F2A541", "#C2453D", "#5A1846"])
    turn = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    xy, top = np.c_[np.cos(turn), np.sin(turn)], np.abs(link).max()
    for k in np.argsort(np.abs(link)):
        a, b = xy[pairs[k]]
        ax.plot(*np.c_[a, b], color=glow(.5 + link[k] / top / 2), lw=.7 + 8 * (link[k] / top) ** 2, alpha=.45 + .5 * abs(link[k]) / top, solid_capstyle="round", zorder=2 + abs(link[k]))
    ax.scatter(*xy.T, s=150 + 650 * main / main.max(), c=main, cmap=node, vmin=0, edgecolor="white", lw=1.8, zorder=8)
    for (x, y), name in zip(xy, names):
        ax.text(1.17 * x, 1.14 * y, name, ha="center", va="center", size=9.5)
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.22, 1.22))
    ax.axis("off")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, main.max()), node), ax, "Main effect", shrink=.42, anchor=(0, .02), aspect=14)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-top, top), glow), ax, "Interaction effect", shrink=.42, anchor=(0, .98), aspect=14)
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
