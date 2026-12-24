"""2维PDP

用二维 PDP 等高线图展示两特征交互对模型预测的平均影响。

数据列（data/data.csv，示例为模拟数据）：Precipitation, mm, Temperature, °C, Soil quality, target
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
from scipy import ndimage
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
    rng = np.random.default_rng(15)
    X = np.c_[rng.uniform(300, 1500, 500), rng.uniform(-2, 26, 500), rng.uniform(0, 1, 500)]
    y = 900 * (1 - np.exp(-.0016 * X[:, 0])) * np.exp(-((X[:, 1] - 17) / 13) ** 2) + 80 * X[:, 2] + rng.normal(0, 25, 500)
    return pd.DataFrame(X, columns=["Precipitation, mm", "Temperature, °C", "Soil quality"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=220, max_depth=4, subsample=.7, random_state=0).fit(X.to_numpy(), y)
    ga, gb = (np.linspace(*np.quantile(X.iloc[:, k], [.02, .98]), 36) for k in (0, 1))
    back = X.sample(60, random_state=0).to_numpy()
    Z = np.tile(back, (36 * 36, 1))
    A, B = np.meshgrid(ga, gb)
    Z[:, 0], Z[:, 1] = np.repeat(A.ravel(), 60), np.repeat(B.ravel(), 60)
    pdp = ndimage.gaussian_filter(model.predict(Z).reshape(36, 36, 60).mean(2), .8, mode="nearest")
    main = pdp.mean(1, keepdims=True) + pdp.mean(0, keepdims=True) - pdp.mean()
    h = np.sqrt(((pdp - main) ** 2).sum() / ((pdp - pdp.mean()) ** 2).sum())
    i, j = np.unravel_index(pdp.argmax(), pdp.shape)
    fig, ax = canvas(f"Productivity peaks near {ga[j]:.0f} mm and {gb[i]:.0f} °C", f"Two-way partial dependence; side curves = one-way averages; interaction share H = {h:.2f}", (7.2, 5.9), mosaic="t.;mr", width_ratios=[4, 1], height_ratios=[1, 4])
    m = ax["m"]
    fill = m.contourf(ga, gb, pdp, levels=14, cmap=SEQ)
    m.clabel(m.contour(ga, gb, pdp, levels=fill.levels[::3], colors="white", linewidths=.9), fontsize=7.5, fmt="%.0f")
    m.scatter(X.iloc[:, 0], X.iloc[:, 1], s=3, color=INK, alpha=.3, lw=0)
    m.scatter(ga[j], gb[i], marker="P", s=130, color=PALETTE[1], edgecolor="white", zorder=3)
    m.set(xlabel=X.columns[0], ylabel=X.columns[1], xlim=(ga[0], ga[-1]), ylim=(gb[0], gb[-1]))
    ax["t"].plot(ga, pdp.mean(0), color=PALETTE[0])
    ax["r"].plot(pdp.mean(1), gb, color=PALETTE[0])
    ax["t"].set(xlim=(ga[0], ga[-1]), xticks=[], ylabel="Mean")
    ax["r"].set(ylim=(gb[0], gb[-1]), yticks=[], xlabel="Mean")
    scale_bar(fig, fill, [ax["m"], ax["r"]], "Predicted productivity")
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
