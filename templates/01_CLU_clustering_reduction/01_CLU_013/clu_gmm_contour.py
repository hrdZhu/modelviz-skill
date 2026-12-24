"""高斯混合模型等高线图

用高斯混合模型的密度等高线和后验归属展示软聚类结果。

数据列（data/data.csv，示例为模拟数据）：feature_1, feature_2
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.mixture import GaussianMixture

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


def demo_data():
    rng = np.random.default_rng(13)
    X = np.vstack([rng.multivariate_normal(m, c, n) for m, c, n in (
        ((0, 0), ((1, .7), (.7, 1)), 130), ((3.4, .6), ((.5, -.3), (-.3, 1.2)), 100), ((1.3, 4), ((1.4, 0), (0, .4)), 90))])
    return pd.DataFrame(X, columns=["feature_1", "feature_2"]).round(3)


def draw(data):
    k, X = 3, data.to_numpy(float)
    model = GaussianMixture(k, random_state=0).fit(X)
    share = model.predict_proba(X)
    fig, ax = canvas("Soft assignment under a three-component mixture",
                     f"Contours = mixture density; faded points have uncertain membership; BIC = {model.bic(X):.0f}", (6.4, 5))
    low, high = X.min(0) - .8, X.max(0) + .8
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 160), np.linspace(low[1], high[1], 160))
    density = np.exp(model.score_samples(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, density, levels=np.linspace(density.max() * .03, density.max(), 9), cmap=SEQ, alpha=.45)
    ax.contour(gx, gy, density, levels=np.linspace(density.max() * .03, density.max(), 9), colors="white", linewidths=.7)
    who, sure = share.argmax(1), share.max(1)
    for c in range(k):
        here = who == c
        ax.scatter(*X[here].T, s=22, color=PALETTE[[1, 2, 3][c]], alpha=np.clip((sure[here] - .3) / .7, .15, 1),
                   edgecolor="white", lw=.4)
        ax.text(*model.means_[c], f"w = {model.weights_[c]:.2f}", ha="center", weight="bold",
                bbox={"fc": "white", "ec": "none", "alpha": .85, "pad": 2})
    ax.set(xlabel="Feature 1", ylabel="Feature 2")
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
