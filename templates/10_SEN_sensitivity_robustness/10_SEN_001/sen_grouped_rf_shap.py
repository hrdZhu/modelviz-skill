"""按指标分组的随机森林SHAP分析图

用分组 SHAP 条形/点图展示随机森林模型中不同指标组的贡献。

数据列（data/data.csv，示例为模拟数据）：Climate:Rain, Climate:Heat, Climate:Sun, Soil:SOC, Soil:Nitrogen, Soil:pH, Human:Grazing, Human:Roads, Terrain:Slope, Terrain:Height, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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
    rng = np.random.default_rng(1)
    cols = ["Climate:Rain", "Climate:Heat", "Climate:Sun", "Soil:SOC", "Soil:Nitrogen", "Soil:pH", "Human:Grazing", "Human:Roads", "Terrain:Slope", "Terrain:Height"]
    X = rng.normal(size=(300, 10))
    y = 2.2 * X[:, 0] - 1.2 * X[:, 1] ** 2 + 1.3 * X[:, 3] + .9 * X[:, 4] - 1.5 * X[:, 6] + .5 * X[:, 8] + rng.normal(0, .6, 300)
    return pd.DataFrame(X, columns=cols).assign(target=y).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = RandomForestRegressor(80, min_samples_leaf=3, n_jobs=1, random_state=0).fit(X.to_numpy(), y)
    phi = pd.DataFrame(shapley(model.predict, X, 10), columns=X.columns)
    weight = phi.abs().mean()
    group = pd.Series({c: c.split(":")[0] for c in X})
    share = (weight.groupby(group).sum() / weight.sum()).sort_values(ascending=False)
    order = [c for g in share.index for c in weight[group == g].sort_values(ascending=False).index]
    y_at, at = {}, 0
    for i, c in enumerate(order):
        at += .6 if i and group[c] != group[order[i - 1]] else 0
        y_at[c] = at
        at += 1
    fig, (dots, bar) = canvas(f"{share.index[0]} factors carry {share.iloc[0]:.0%} of the model's explanation", "Random forest with sampled Shapley values; dot colour = feature value from low (red) to high (blue)", (9, 5.6), ncols=2, sharey=True, width_ratios=[1.8, 1])
    for c in order:
        dots.scatter(phi[c], y_at[c] + swarm(phi[c], 40, .38), c=X[c].rank(pct=True), cmap=DIV, s=8, lw=0)
        color = PALETTE[list(share.index).index(group[c])]
        bar.barh(y_at[c], weight[c], height=.62, color=color)
        bar.text(weight[c] + weight.max() * .02, y_at[c], f"{weight[c]:.2f}", va="center", size=8.5)
    for k, g in enumerate(share.index):
        own = [y_at[c] for c in order if group[c] == g]
        bar.plot([weight.max() * 1.22] * 2, [own[0] - .35, own[-1] + .35], color=PALETTE[k], lw=4, solid_capstyle="butt")
        bar.text(weight.max() * 1.27, np.mean(own), f"{g}\n{share[g]:.0%}", va="center", weight="bold")
    dots.axvline(0, color=INK, lw=.9)
    dots.set(yticks=[y_at[c] for c in order], yticklabels=[c.split(":")[1] for c in order], ylim=(at - .4, -.7), xlabel="Shapley value")
    bar.set(xlabel="Mean |Shapley value|", xlim=(0, weight.max() * 1.6))
    for ax in (dots, bar):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, 1), DIV), dots, "Feature value (rank)", location="bottom", shrink=.5)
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
