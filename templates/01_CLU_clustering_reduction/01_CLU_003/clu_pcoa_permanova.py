"""PCoA分析图

用 PCoA 坐标、置信椭圆和组间检验展示样本群落或距离矩阵差异。

数据列（data/data.csv，示例为模拟数据）：group, taxon_1, taxon_2, taxon_3, taxon_4, taxon_5, taxon_6, taxon_7, taxon_8, taxon_9, taxon_10, taxon_11, taxon_12, taxon_13, taxon_14
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.spatial.distance import pdist, squareform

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


def cloud(ax, x, y, color, scale=2.0):
    """Covariance ellipse at ``scale`` standard deviations."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = vectors @ (scale * np.sqrt(values)[:, None] * np.array([np.cos(turn), np.sin(turn)]))
    ax.fill(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, alpha=0.12, lw=0)
    ax.plot(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, lw=1.1)


def demo_data():
    rng = np.random.default_rng(3)
    rows = []
    for k, g in enumerate(["Forest", "Wetland", "Cropland", "Grassland"]):
        base = rng.gamma(1.1, 1, 14) + .15
        rows += [[g, *np.round(rng.dirichlet(base * 9 * rng.uniform(.6, 1.6)) * 1000)] for _ in range(55)]
    return pd.DataFrame(rows, columns=["group", *(f"taxon_{i + 1}" for i in range(14))])


def draw(data):
    group, groups = data["group"].to_numpy(), list(data["group"].unique())
    D = squareform(pdist(data.iloc[:, 1:], "braycurtis"))
    n = len(D)
    J = np.eye(n) - 1 / n
    w, v = np.linalg.eigh(-.5 * J @ D ** 2 @ J)
    xy, share = v[:, [-1, -2]] * np.sqrt(w[[-1, -2]]), w[[-1, -2]] / w[w > 0].sum()

    def pseudo_f(label):
        within = sum((D[np.ix_(label == g, label == g)] ** 2).sum() / 2 / (label == g).sum() for g in groups)
        total = (D ** 2).sum() / 2 / n
        return (total - within) / (len(groups) - 1) / (within / (n - len(groups))), 1 - within / total

    rng = np.random.default_rng(0)
    f, r2 = pseudo_f(group)
    p = (np.sum([pseudo_f(rng.permutation(group))[0] >= f for _ in range(299)]) + 1) / 300
    tones = ["#1F7A6D", "#3E7CB9", "#E9A23B", "#C2456B"]
    fig, ax = canvas("Community composition differs by land use", f"PCoA on Bray–Curtis distance with density contours; PERMANOVA F = {f:.1f}, R² = {r2:.2f}, p = {p:.3f}", (8, 7), mosaic="t.;mr;b.", width_ratios=[5, 1.1], height_ratios=[1.1, 5, 1.1])
    main, pad = ax["m"], .12 * np.ptp(xy, 0)
    lo, hi = xy.min(0) - pad, xy.max(0) + pad
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 90), np.linspace(lo[1], hi[1], 90))
    main.axhline(0, color="#B8C2CB", lw=.8, ls="--"), main.axvline(0, color="#B8C2CB", lw=.8, ls="--")
    for k, (g, c, m) in enumerate(zip(groups, tones, "osD^")):
        q = xy[group == g]
        z = stats.gaussian_kde(q.T)([gx.ravel(), gy.ravel()]).reshape(gx.shape)
        shade = LinearSegmentedColormap.from_list("t", ["#FFFFFF00", c])
        main.contourf(gx, gy, z, np.linspace(z.max() * .08, z.max(), 7), cmap=shade, alpha=.38)
        main.plot(*np.stack([q, np.tile(q.mean(0), (len(q), 1)), np.full_like(q, np.nan)], 1).reshape(-1, 2).T, color=c, lw=.35, alpha=.55)
        main.scatter(*q.T, s=24, color=c, marker=m, edgecolor="white", lw=.5, label=g, zorder=3)
        cloud(main, *q.T, c, 2.45)
        main.scatter(*q.mean(0), s=110, color=c, marker=m, edgecolor=INK, lw=1.3, zorder=5)
        for key, axis in (("t", 0), ("r", 1)):
            grid = np.linspace(lo[axis], hi[axis], 200)
            d = stats.gaussian_kde(q[:, axis])(grid)
            (ax[key].fill_between if axis == 0 else ax[key].fill_betweenx)(grid, d, color=c, alpha=.42, lw=0)
            ax[key].plot(*((grid, d) if axis == 0 else (d, grid)), color=c, lw=1.1)
        ax["b"].boxplot([q[:, 0]], positions=[k], orientation="horizontal", widths=.65, patch_artist=True, boxprops={"facecolor": c, "alpha": .8, "lw": .7}, medianprops={"color": "white"}, flierprops={"ms": 2.5})
    main.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), ylabel=f"PCoA 2 ({share[1]:.1%})")
    main.spines[:].set_visible(True)
    main.legend(ncols=2, loc="upper left", handletextpad=.2, columnspacing=1)
    ax["t"].set(xlim=(lo[0], hi[0]), ylim=(0, None)), ax["r"].set(ylim=(lo[1], hi[1]), xlim=(0, None))
    ax["t"].axis("off"), ax["r"].axis("off")
    ax["b"].set(xlim=(lo[0], hi[0]), xlabel=f"PCoA 1 ({share[0]:.1%})", yticks=range(len(groups)), yticklabels=groups)
    ax["b"].tick_params(axis="y", length=0, labelsize=7.5)
    main.set_xticklabels([])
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
