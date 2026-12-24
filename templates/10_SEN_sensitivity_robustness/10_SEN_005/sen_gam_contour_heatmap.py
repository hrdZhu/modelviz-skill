"""GAM非线性影响等高线热力图

用 GAM 二维等高线热力图展示两个变量交互下的非线性响应。

数据列（data/data.csv，示例为模拟数据）：Temperature, Moisture, Nitrogen, Growth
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
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import SplineTransformer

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(5)
    T, W, N = rng.uniform(5, 35, 500), rng.uniform(0, 100, 500), rng.uniform(0, 200, 500)
    y = 10 * np.exp(-((T - 22) / 8) ** 2) * (W / (W + 25)) + 3 * (N / 200) ** .6 * W / 100 + .02 * (T - 20) * (N - 100) / 20 + rng.normal(0, .5, 500)
    return pd.DataFrame({"Temperature": T, "Moisture": W, "Nitrogen": N, "Growth": y}).round(3)


def draw(data):
    names, target = list(data.columns[:3]), data.columns[3]
    pairs, X, y = list(combinations(range(3), 2)), data.iloc[:, :3].to_numpy(), data[target].to_numpy()

    def tensor(Z):  # additive splines plus pairwise products: a compact GAM with ti() terms
        B = [s.transform(Z[:, [k]]) for k, s in enumerate(splines)]
        return np.hstack([*B, *(np.einsum("ij,ik->ijk", B[a], B[b]).reshape(len(Z), -1) for a, b in pairs)])

    splines = [SplineTransformer(5, degree=3, include_bias=False).fit(X[:, [k]]) for k in range(3)]
    model = Ridge(.05).fit(tensor(X), y)
    fields = []
    for a, b in pairs:
        ga, gb = np.linspace(X[:, a].min(), X[:, a].max(), 60), np.linspace(X[:, b].min(), X[:, b].max(), 60)
        Z = np.tile(np.median(X, 0), (3600, 1))
        Z[:, a], Z[:, b] = (v.ravel() for v in np.meshgrid(ga, gb))
        fields.append((ga, gb, model.predict(tensor(Z)).reshape(60, 60)))
    levels = np.linspace(min(f[2].min() for f in fields), max(f[2].max() for f in fields), 13)
    fig, axes = canvas(f"Warm, moist conditions give the fastest {target.lower()}", f"Spline GAM with pairwise terms, R² = {r2_score(y, model.predict(tensor(X))):.2f}; third variable at its median; cross = maximum", (10, 3.9), ncols=3)
    for ax, (a, b), (ga, gb, f) in zip(axes, pairs, fields):
        mesh = ax.contourf(ga, gb, f, levels=levels, cmap=SEQ)
        lines = ax.contour(ga, gb, f, levels=levels[::2], colors="white", linewidths=.8)
        ax.clabel(lines, fontsize=7, fmt="%.0f")
        ax.scatter(X[:, a], X[:, b], s=2, color=INK, alpha=.25, lw=0)
        i, j = np.unravel_index(f.argmax(), f.shape)
        ax.scatter(ga[j], gb[i], marker="P", s=90, color=PALETTE[1], edgecolor="white", zorder=3, clip_on=False)
        ax.set(xlabel=names[a], ylabel=names[b])
        ax.spines[:].set_visible(False)
        panel(ax, f"{names[a]} × {names[b].lower()}")
    scale_bar(fig, mesh, axes, target, format="%.0f")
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
