"""典型相关分析图 CCA

展示两组变量典型变量得分的相关与载荷结构。

数据列（data/data.csv，示例为模拟数据）：env:Rain, env:Moisture, env:Heat, env:Sand, env:SOC, bio:Height, bio:Root ratio, bio:Leaf mass, bio:Cover
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Patch
from scipy import stats
from sklearn.cross_decomposition import CCA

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


def trend_band(ax, x, y, color, level=0.95):
    """Least-squares line with its confidence band; returns the scipy fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fit, grid = stats.linregress(x, y), np.linspace(x.min(), x.max(), 80)
    centre = fit.intercept + fit.slope * grid
    resid = y - fit.intercept - fit.slope * x
    sigma = np.sqrt((resid ** 2).sum() / (len(x) - 2))
    half = stats.t.ppf((1 + level) / 2, len(x) - 2) * sigma * np.sqrt(
        1 / len(x) + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    ax.fill_between(grid, centre - half, centre + half, color=color, alpha=0.16, lw=0)
    ax.plot(grid, centre, color=color)
    return fit


def demo_data():
    rng = np.random.default_rng(28)
    f = rng.normal(size=(120, 2))
    a = f @ np.array([[1, .8, -.7, .1, .2], [0, .3, .2, 1, -.8]]) + rng.normal(0, .6, (120, 5))
    b = f @ np.array([[.9, -.8, .2, .5], [.1, .2, .9, -.4]]) + rng.normal(0, .7, (120, 4))
    return pd.DataFrame(np.c_[a, b], columns=["env:Rain", "env:Moisture", "env:Heat", "env:Sand", "env:SOC", "bio:Height", "bio:Root ratio", "bio:Leaf mass", "bio:Cover"]).round(4)


def draw(data):
    A, B = data.filter(like="env:"), data.filter(like="bio:")
    U, V = CCA(2, max_iter=2000).fit(A, B).transform(A, B)
    r = [stats.pearsonr(U[:, k], V[:, k])[0] for k in (0, 1)]
    fig, (ax, load) = canvas(f"Environment and vegetation share one strong axis (r = {r[0]:.2f})", f"Left: first pair of canonical variates; right: loadings on both axes (second pair r = {r[1]:.2f})", (9.2, 4.7), ncols=2)
    dots = ax.scatter(U[:, 0], V[:, 0], c=A.iloc[:, 0], cmap=SEQ, s=34, edgecolor="white", lw=.6)
    trend_band(ax, U[:, 0], V[:, 0], PALETTE[1])
    ax.set(xlabel="Environmental variate 1", ylabel="Vegetation variate 1")
    scale_bar(fig, dots, ax, f"{A.columns[0][4:]} (standardised)", location="bottom", shrink=.6)
    for r0 in (.5, 1):
        load.add_patch(Circle((0, 0), r0, fill=False, ec=HAIR, lw=1.2))
    load.axhline(0, color=HAIR, lw=1)
    load.axvline(0, color=HAIR, lw=1)
    for frame, score, color in ((A, U, PALETTE[0]), (B, V, PALETTE[2])):
        for c in frame:
            tip = np.array([stats.pearsonr(frame[c], score[:, k])[0] for k in (0, 1)])
            load.annotate("", tip, (0, 0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.8})
            load.text(*(tip * (1 + .13 / np.hypot(*tip))), c[4:], ha="center", va="center", color=color, weight="bold", size=8.8)
    load.set(xlim=(-1.3, 1.3), ylim=(-1.2, 1.2), aspect="equal", xlabel="Loading on axis 1", ylabel="Loading on axis 2")
    load.legend(handles=[Patch(color=PALETTE[0], label="Environment"), Patch(color=PALETTE[2], label="Vegetation")], loc="lower right")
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
