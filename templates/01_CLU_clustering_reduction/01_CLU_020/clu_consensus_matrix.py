"""共识聚类矩阵图

用重采样共识矩阵与 CDF 曲线评估聚类结果的稳定性。

数据列（data/data.csv，示例为模拟数据）：x1, x2, x3, x4, x5
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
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
    rng = np.random.default_rng(20)
    X = np.vstack([rng.normal(c, 1.0, (25, 5)) for c in (rng.normal(0, 1.9, (3, 5)))])
    return pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(5)]).round(3)


def consensus(X, k, rounds=40):
    rng, n = np.random.default_rng(k), len(X)
    together, seen = np.zeros((n, n)), np.zeros((n, n))
    for r in range(rounds):
        pick = rng.choice(n, int(.8 * n), replace=False)
        lab = KMeans(k, n_init=2, random_state=r).fit_predict(X[pick])
        together[np.ix_(pick, pick)] += lab[:, None] == lab
        seen[np.ix_(pick, pick)] += 1
    return together / np.maximum(seen, 1)


def draw(data):
    X = StandardScaler().fit_transform(data)
    result = {k: consensus(X, k) for k in (2, 3, 4, 5)}
    upper = np.triu_indices(len(X), 1)
    vague = {k: np.mean((m[upper] > .1) & (m[upper] < .9)) for k, m in result.items()}
    best = min(vague, key=vague.get)
    M = result[best]
    order = hierarchy.leaves_list(hierarchy.linkage(squareform(1 - M, checks=False), "average"))
    fig, (left, right) = canvas(f"Resampling supports k = {best}",
                                "Share of 40 subsamples in which two samples cluster together", (8.6, 4.5), ncols=2)
    mesh = left.imshow(M[np.ix_(order, order)], cmap=SEQ, vmin=0, vmax=1)
    left.set(xticks=[], yticks=[])
    panel(left, f"Consensus matrix, k = {best}")
    scale_bar(fig, mesh, left, "Consensus", location="bottom", shrink=.6)
    for i, (k, m) in enumerate(result.items()):
        right.ecdf(m[upper], color=PALETTE[i], lw=2.6 if k == best else 1.3, label=f"k = {k}  (ambiguous {vague[k]:.0%})")
    right.axvspan(.1, .9, color=HAIR, alpha=.45, lw=0)
    right.set(xlabel="Consensus index", ylabel="Cumulative share of pairs", xlim=(0, 1))
    panel(right, "Consensus CDF")
    right.legend(loc="lower right")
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
