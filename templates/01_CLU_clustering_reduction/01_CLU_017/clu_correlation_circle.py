"""主成分相关圆图

用单位圆内的变量向量展示变量与前两个主成分的相关性和表示质量。

数据列（data/data.csv，示例为模拟数据）：Speed, Power, Weight, Range, Price, Comfort, Noise, Colour
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from sklearn.decomposition import PCA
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(17)
    a, b = rng.normal(size=(2, 100))
    cols = {"Speed": a, "Power": a + .4 * b, "Weight": .8 * a - .5 * b, "Range": -.7 * a + .6 * b,
            "Price": .5 * a + .8 * b, "Comfort": b, "Noise": -.3 * a - .7 * b, "Colour": 0 * a}
    return pd.DataFrame({k: v + rng.normal(0, .45, 100) for k, v in cols.items()}).round(3)


def draw(data):
    Z = StandardScaler().fit_transform(data)
    model = PCA(2)
    score = model.fit_transform(Z)
    xy = np.array([[np.corrcoef(Z[:, i], score[:, k])[0, 1] for k in range(2)] for i in range(Z.shape[1])])
    quality = (xy ** 2).sum(1)
    fig, ax = canvas("Variables on the first factorial plane",
                     "Arrow length near the unit circle means the plane represents the variable well", (5.8, 5.8))
    for r in (1, .5):
        ax.add_patch(Circle((0, 0), r, fill=False, ec=MUTED if r == 1 else HAIR, lw=1))
    ax.axhline(0, color=HAIR, zorder=0)
    ax.axvline(0, color=HAIR, zorder=0)
    for (x, y), q, name in zip(xy, quality, data):
        color = SEQ(.25 + .75 * q)
        ax.annotate("", (x, y), (0, 0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})
        ax.text(x * 1.1, y * 1.1, name, ha="left" if x > 0 else "right", va="center", size=9)
    dots = ax.scatter(*xy.T, c=quality, cmap=SEQ, vmin=-.33, vmax=1, s=1)
    bar = scale_bar(fig, dots, ax, "Quality of representation (cos²)", shrink=.5)
    bar.ax.set_ylim(0, 1)
    share = model.explained_variance_ratio_
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.15, 1.15), aspect="equal", xlabel=f"PC1 ({share[0]:.0%})", ylabel=f"PC2 ({share[1]:.0%})")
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
