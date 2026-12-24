"""聚类分析综合报告图

组合展示簇数选择、投影散点、轮廓系数与特征画像。

数据列（data/data.csv，示例为模拟数据）：Income, Density, Jobs, Green, Transit, Price
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def cloud(ax, x, y, color, scale=2.0):
    """Covariance ellipse at ``scale`` standard deviations."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = vectors @ (scale * np.sqrt(values)[:, None] * np.array([np.cos(turn), np.sin(turn)]))
    ax.fill(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, alpha=0.12, lw=0)
    ax.plot(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, lw=1.1)


def demo_data():
    rng = np.random.default_rng(10)
    X = np.vstack([rng.normal(c, 1, (n, 6)) for c, n in zip(rng.normal(0, 2.1, (4, 6)), (60, 50, 40, 45))])
    return pd.DataFrame(X, columns=["Income", "Density", "Jobs", "Green", "Transit", "Price"]).round(3)


def draw(data):
    Z, ks = StandardScaler().fit_transform(data), range(2, 8)
    runs = {k: KMeans(k, n_init=6, random_state=0).fit(Z) for k in ks}
    width = {k: silhouette_samples(Z, m.labels_) for k, m in runs.items()}
    best = max(ks, key=lambda k: width[k].mean())
    label, sil = runs[best].labels_, width[best]
    plane = PCA(2).fit(Z)
    xy = plane.transform(Z)
    fig, axes = canvas(f"{best} neighbourhood types", f"k-means on standardised data; mean silhouette {sil.mean():.2f}", (8.8, 6.2), nrows=2, ncols=2)
    a, b, c, d = axes.flat
    a.plot(ks, [width[k].mean() for k in ks], color=INK, marker="o", mec="white", ms=7)
    a.scatter(best, sil.mean(), s=170, facecolor="none", edgecolor=PALETTE[3], lw=2)
    a.set(xlabel="k", ylabel="Mean silhouette")
    panel(a, "a  Choice of k")
    for k in range(best):
        b.scatter(*xy[label == k].T, s=18, color=PALETTE[k], alpha=.8, lw=0)
        cloud(b, *xy[label == k].T, PALETTE[k])
        b.text(*xy[label == k].mean(0), k + 1, weight="bold", ha="center", va="center", bbox={"boxstyle": "circle", "fc": "white", "ec": PALETTE[k]})
    b.set(xlabel=f"PC1 ({plane.explained_variance_ratio_[0]:.0%})", ylabel=f"PC2 ({plane.explained_variance_ratio_[1]:.0%})")
    panel(b, "b  Projection")
    low = 0
    for k in range(best):
        v = np.sort(sil[label == k])
        c.fill_betweenx(np.arange(low, low + len(v)), 0, v, color=PALETTE[k], lw=0)
        c.text(-.02, low + len(v) / 2, f"{k + 1}  (n = {len(v)})", ha="right", va="center", size=8)
        low += len(v) + 6
    c.axvline(sil.mean(), color=INK, ls="--", lw=1)
    c.set(yticks=[], xlabel="Silhouette width")
    c.spines["left"].set_visible(False)
    panel(c, "c  Cluster quality")
    centre = np.array([Z[label == k].mean(0) for k in range(best)])
    mesh = d.imshow(centre, cmap=DIV, vmin=-1.6, vmax=1.6, aspect="auto")
    for (i, j), v in np.ndenumerate(centre):
        d.text(j, i, f"{v:+.1f}", ha="center", va="center", size=8, color=ink_on(DIV((v + 1.6) / 3.2)))
    d.set(xticks=range(data.shape[1]), xticklabels=data.columns, yticks=range(best), yticklabels=range(1, best + 1))
    bare(d)
    panel(d, "d  Profile (z-score)")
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
