"""SHAP交互作用矩阵热图

用 SHAP 交互矩阵热图和小蜂群图展示成对特征互作模式。

数据列（data/data.csv，示例为模拟数据）：Rain, Heat, Soil C, Clay, Slope, Roads, target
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])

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
    rng = np.random.default_rng(12)
    X = rng.uniform(-1, 1, (260, 6))
    y = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 2.6 * X[:, 0] * X[:, 1] + 1.7 * X[:, 2] * X[:, 3] + .9 * X[:, 4] + rng.normal(0, .15, 260)
    return pd.DataFrame(X, columns=["Rain", "Heat", "Soil C", "Clay", "Slope", "Roads"]).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=180, random_state=0).fit(X.to_numpy(), y)
    pair, single, n = interaction(model.predict, X, 6), shapley(model.predict, X, 16), X.shape[1]
    values = pair / 2  # split each interaction between its two features
    values[:, range(n), range(n)] = single - values.sum(2)
    size = np.abs(values).mean(0)
    off = size - np.diag(np.diag(size))
    i, j = np.unravel_index(off.argmax(), off.shape)
    order, limit = np.abs(single).mean(0).argsort()[::-1], np.quantile(np.abs(values), .999)
    fig, axes = canvas(f"{X.columns[i]} and {X.columns[j].lower()} interact most", "Upper: mean |interaction value|; diagonal: pure main effect; lower: values of single samples, colour = row feature", (8, 7.2), nrows=n, ncols=n)
    fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=0, hspace=0)
    for a, r in enumerate(order):
        for b, c in enumerate(order):
            ax = axes[a, b]
            ax.set(xticks=[], yticks=[])
            if a < b:
                shade = SEQ(off[r, c] / off.max())
                ax.set_facecolor(shade)
                ax.spines[:].set_visible(False)
                ax.text(.5, .5, f"{off[r, c]:.2f}", transform=ax.transAxes, ha="center", va="center", color=ink_on(shade), weight="bold")
            else:
                v = values[:, r, c]
                ax.axvline(0, color=HAIR, lw=1)
                ax.scatter(v, swarm(v, 30), c=X.iloc[:, r], cmap=DIV, s=5, lw=0)
                ax.set(xlim=(-limit, limit), ylim=(-.6, .6))
                ax.spines[:].set(visible=True, color=INK if a == b else HAIR)
            if a == 0:
                ax.set_title(X.columns[c], size=9, weight="bold")
            if b == 0:
                ax.set_ylabel(X.columns[r], weight="bold")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, off.max()), SEQ), axes, "Mean |interaction value|", shrink=.5)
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
