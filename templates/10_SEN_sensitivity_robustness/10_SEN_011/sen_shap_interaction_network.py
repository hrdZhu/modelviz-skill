"""SHAP交互特征网络图

用网络图展示 SHAP 交互作用中变量之间的连接强度和方向。

数据列（data/data.csv，示例为模拟数据）：Rain, Heat, Nitrogen, Clay, Slope, Light, Wind, pH, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats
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


def demo_data():
    rng = np.random.default_rng(11)
    names = ["Rain", "Heat", "Nitrogen", "Clay", "Slope", "Light", "Wind", "pH"]
    X = rng.uniform(-1, 1, (300, 8))
    y = 2 * X[:, 0] + 1.5 * X[:, 1] + 2.8 * X[:, 0] * X[:, 2] - 2.4 * X[:, 1] * X[:, 5] + 1.6 * X[:, 3] * X[:, 0] + 1.1 * X[:, 4] * X[:, 6] + .8 * X[:, 7] + rng.normal(0, .15, 300)
    return pd.DataFrame(X, columns=names).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=0).fit(X.to_numpy(), y)
    main = np.abs(shapley(model.predict, X, 16)).mean(0)
    values, Z, n = interaction(model.predict, X, 5), stats.zscore(X.to_numpy()), X.shape[1]
    size = np.abs(values).mean(0)
    # direction: does the pair push the prediction up when both features move the same way?
    sign = np.array([[np.sign((values[:, i, j] * Z[:, i] * Z[:, j]).mean()) for j in range(n)] for i in range(n)])
    pairs = sorted(combinations(range(n), 2), key=lambda p: size[p])
    i, j = pairs[-1]
    angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(angle), np.sin(angle)]
    fig, ax = canvas(f"{X.columns[i]} × {X.columns[j].lower()} is the strongest interaction", "Node area = main effect, link width = interaction strength; ten strongest links in colour with values", (7, 6.4))
    for rank, (a, b) in enumerate(pairs):
        strong = rank >= len(pairs) - 10 and size[a, b] > .12 * size.max()
        color = "#DDE4EA" if not strong else PALETTE[0] if sign[a, b] > 0 else PALETTE[3]
        ax.plot(*pos[[a, b]].T, color=color, lw=.8 + 13 * size[a, b] / size.max() if strong else .8, alpha=.8, solid_capstyle="round", zorder=1 + strong)
        if strong:
            ax.text(*(.6 * pos[a] + .4 * pos[b]), f"{size[a, b]:.2f}", ha="center", va="center", size=8.2, zorder=5, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.scatter(*pos.T, s=250 + 1500 * main / main.max(), color="#40566B", edgecolor="white", lw=2, zorder=4)
    for p, c, m in zip(pos, X, main):
        ax.text(*(p * 1.3), f"{c}\n{m:.2f}", ha="center", va="center", weight="bold")
    ax.set(xlim=(-1.55, 1.55), ylim=(-1.45, 1.45), aspect="equal")
    ax.set_axis_off()
    fig.legend(handles=[Line2D([], [], color=PALETTE[0], lw=5, label="mutual enhancement"), Line2D([], [], color=PALETTE[3], lw=5, label="mutual suppression")], loc="outside lower center", ncols=2)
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
