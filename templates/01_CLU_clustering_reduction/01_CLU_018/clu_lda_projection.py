"""线性判别投影图

用线性判别分析寻找最能区分已知类别的投影方向，并展示各轴分布。

数据列（data/data.csv，示例为模拟数据）：status, CRP, IL6, WBC, Hb, Age
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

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
    rng = np.random.default_rng(18)
    centre = {"Healthy": (0, 0, 0, 0, 0), "Mild": (1.6, .8, 0, -.5, 0), "Severe": (2.4, 2.9, .4, -1.3, .3)}
    rows = [[k, *rng.normal(v, 1)] for k, v in centre.items() for _ in range(60)]
    return pd.DataFrame(rows, columns=["status", "CRP", "IL6", "WBC", "Hb", "Age"]).round(3)


def draw(data):
    y = data["status"].to_numpy()
    model = LinearDiscriminantAnalysis(n_components=2)
    xy = model.fit_transform(data.drop(columns="status"), y)
    share = model.explained_variance_ratio_
    fig, ax = canvas("Disease stages separate along the first discriminant",
                     f"Linear discriminant analysis; resubstitution accuracy {model.score(data.drop(columns='status'), y):.0%}",
                     (6.6, 5.4), mosaic="t.;sr", height_ratios=[1, 4], width_ratios=[4, 1])
    for i, name in enumerate(pd.unique(y)):
        pts, color = xy[y == name], PALETTE[[2, 1, 3][i]]
        ax["s"].scatter(*pts.T, s=26, color=color, alpha=.8, edgecolor="white", lw=.5, label=name)
        cloud(ax["s"], *pts.T, color)
        for key, axis in (("t", 0), ("r", 1)):
            grid = np.linspace(xy[:, axis].min() - 1, xy[:, axis].max() + 1, 200)
            height = stats.gaussian_kde(pts[:, axis])(grid)
            if key == "t":
                ax[key].fill_between(grid, height, color=color, alpha=.45, lw=0)
            else:
                ax[key].fill_betweenx(grid, height, color=color, alpha=.45, lw=0)
    ax["t"].sharex(ax["s"])
    ax["r"].sharey(ax["s"])
    ax["t"].axis("off")
    ax["r"].axis("off")
    ax["s"].set(xlabel=f"LD1 ({share[0]:.0%})", ylabel=f"LD2 ({share[1]:.0%})")
    ax["s"].legend(loc="best")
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
