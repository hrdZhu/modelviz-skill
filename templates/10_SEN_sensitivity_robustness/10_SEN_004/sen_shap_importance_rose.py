"""SHAP重要性玫瑰图

用 SHAP 重要性玫瑰图和蜂群图展示特征贡献方向与强度。

数据列（data/data.csv，示例为模拟数据）：Rain, Heat, Slope, Soil N, Wind, Clay, Light, Roads, pH, Grazing, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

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
    rng = np.random.default_rng(4)
    names = ["Rain", "Heat", "Slope", "Soil N", "Wind", "Clay", "Light", "Roads", "pH", "Grazing"]
    X = rng.normal(size=(280, 10))
    y = X @ [2, -1.6, .5, 1.3, -.3, .4, .9, -.6, .15, -1.1] + rng.normal(0, .5, 280)
    return pd.DataFrame(X, columns=names).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = RandomForestRegressor(80, min_samples_leaf=3, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 10), columns=X.columns)
    weight = phi.abs().mean().sort_values(ascending=False)
    sign = pd.Series({c: stats.spearmanr(X[c], phi[c])[0] for c in weight.index})
    fig = plt.figure(figsize=(10, 5.4), layout="constrained")
    fig.get_layout_engine().set(rect=(.01, .01, .98, .87))
    fig.text(.016, .972, f"{weight.index[0]} and {weight.index[1].lower()} act most strongly, in opposite directions", size=13, weight="bold", va="top")
    fig.text(.016, .92, "Rose: petal radius = mean |Shapley value|, colour = direction of effect; right: individual samples", size=8.8, color=MUTED, va="top")
    rose, bee = fig.add_subplot(121, projection="polar"), fig.add_subplot(122)
    n, hole = len(weight), .35 * weight.max()
    angle = 2 * np.pi * np.arange(n) / n
    rose.set(theta_offset=np.pi / 2, theta_direction=-1, ylim=(0, weight.max() + hole * 1.8))
    tint = [PALETTE[0] if sign[c] > 0 else PALETTE[3] for c in weight.index]
    rose.bar(angle, weight, bottom=hole, width=2 * np.pi / n * .92, color=tint, alpha=.88, lw=0)
    for a, (c, v) in zip(angle, weight.items()):
        rose.text(a, hole + v + weight.max() * .24, f"{c}\n{v:.2f}", ha="center", va="center", size=8.5, weight="bold")
    rose.text(0, 0, "mean\n|φ|", ha="center", va="center", color=MUTED)
    rose.set_axis_off()
    for i, c in enumerate(weight.index):
        bee.scatter(phi[c], i + swarm(phi[c], 36, .36), c=X[c].rank(pct=True), cmap=DIV, s=8, lw=0)
    bee.axvline(0, color=INK, lw=.9)
    bee.set(yticks=range(n), yticklabels=weight.index, ylim=(n - .4, -.6), xlabel="Shapley value")
    bee.tick_params(axis="y", length=0, labelcolor=INK)
    bee.spines["left"].set_visible(False)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, 1), DIV), bee, "Feature value (rank)")
    fig.legend(handles=[Patch(color=PALETTE[0], label="raises prediction"), Patch(color=PALETTE[3], label="lowers prediction")], loc="lower left", ncols=2)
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
