"""PCoA分析图

用 PCoA 坐标、置信椭圆和组间检验展示样本群落或距离矩阵差异。

数据列（data/data.csv，示例为模拟数据）：group, taxon_1, taxon_2, taxon_3, taxon_4, taxon_5, taxon_6, taxon_7, taxon_8, taxon_9, taxon_10, taxon_11, taxon_12
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    base = rng.gamma(2, 1, 12)
    rows = []
    for g, name in enumerate(["Forest", "Wetland", "Cropland"]):
        shift = np.exp(rng.normal(0, .55, 12))
        for _ in range(18):
            rows.append([name, *rng.poisson(20 * base * shift * rng.gamma(6, 1 / 6, 12))])
    return pd.DataFrame(rows, columns=["group", *[f"taxon_{i + 1}" for i in range(12)]])


def permanova(square, labels, rounds=499):
    """Pseudo-F with a permutation p-value on a squared-distance matrix."""
    n, groups = len(labels), np.unique(labels)

    def statistic(lab):
        within = sum(square[np.ix_(lab == g, lab == g)].sum() / (2 * (lab == g).sum()) for g in groups)
        total = square.sum() / (2 * n)
        k = len(groups)
        return (total - within) / (k - 1) / (within / (n - k)), 1 - within / total

    observed, r2 = statistic(labels)
    rng = np.random.default_rng(0)
    beaten = sum(statistic(rng.permutation(labels))[0] >= observed for _ in range(rounds))
    return observed, r2, (beaten + 1) / (rounds + 1)


def draw(data):
    labels, counts = data["group"].to_numpy(), data.drop(columns="group")
    square = squareform(pdist(counts, "braycurtis")) ** 2
    n = len(square)
    centre = np.eye(n) - 1 / n
    values, vectors = np.linalg.eigh(-.5 * centre @ square @ centre)
    keep = np.argsort(values)[::-1][:2]
    xy = vectors[:, keep] * np.sqrt(values[keep])
    share = values[keep] / values[values > 0].sum()
    f, r2, p = permanova(square, labels)
    fig, ax = canvas("Community composition differs by land use",
                     f"PCoA on Bray-Curtis distance; PERMANOVA F = {f:.1f}, R² = {r2:.2f}, p = {p:.3f}",
                     (6.4, 5.2), mosaic="s;b", height_ratios=[5, 1], sharex=True)
    for i, name in enumerate(pd.unique(labels)):
        pts, color = xy[labels == name], PALETTE[i]
        cloud(ax["s"], pts[:, 0], pts[:, 1], color, 2)
        ax["s"].scatter(*pts.T, color=color, s=34, edgecolor="white", lw=.7, marker="o^s"[i], label=name)
        ax["b"].boxplot(pts[:, 0], positions=[-i], orientation="horizontal", widths=.55,
                        patch_artist=True, showfliers=False, medianprops={"color": "white"},
                        boxprops={"facecolor": color, "lw": 0}, whiskerprops={"color": color},
                        capprops={"visible": False})
    ax["s"].axhline(0, color=HAIR, zorder=0)
    ax["s"].axvline(0, color=HAIR, zorder=0)
    ax["s"].set_ylabel(f"PCo2 ({share[1]:.1%})")
    ax["s"].legend(loc="best")
    ax["b"].set(xlabel=f"PCo1 ({share[0]:.1%})", yticks=[])
    ax["b"].spines["left"].set_visible(False)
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
