"""Sobol 二阶交互矩阵图

用矩阵展示参数两两之间的 Sobol 二阶交互指数。

数据列（data/data.csv，示例为模拟数据）：parameter, low, high
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
from scipy import stats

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    return pd.DataFrame({"parameter": ["Rate", "Capacity", "Yield", "Loss", "Lag", "Price"], "low": [-3.1416] * 6, "high": [3.1416] * 6})


def model(X):  # replace: rows are samples, columns follow the parameter table
    a, b, c, d, e, g = X.T
    return np.sin(a) + 4 * np.sin(b) ** 2 + .08 * c ** 4 * np.sin(a) + 1.2 * np.sin(d) * np.cos(e) + .4 * g


def draw(data):
    N, k = 8192, len(data)
    low, span = data["low"].to_numpy(), (data["high"] - data["low"]).to_numpy()
    cube = stats.qmc.Sobol(2 * k, seed=1).random(N)
    A, B = cube[:, :k], cube[:, k:]
    f = lambda U: model(low + U * span)

    def swap(P, Q, i):
        C = P.copy()
        C[:, i] = Q[:, i]
        return f(C)

    fa, fb = f(A), f(B)
    var = np.r_[fa, fb].var()
    AB, BA = np.array([swap(A, B, i) for i in range(k)]), np.array([swap(B, A, i) for i in range(k)])
    first = (fb * (AB - fa)).mean(1) / var
    S = np.diag(first)
    for i, j in combinations(range(k), 2):
        S[i, j] = S[j, i] = ((BA[i] * AB[j] - fa * fb).mean() / var) - first[i] - first[j]
    S = np.clip(S, 0, None)
    pair = np.triu(S, 1)
    a, b = np.unravel_index(pair.argmax(), pair.shape)
    names = data["parameter"]
    fig, ax = canvas(f"{names[a]} and {names[b].lower()} act jointly (S₂ = {pair.max():.2f})", f"Diagonal = first-order index, below = second-order index; {S.trace() + pair.sum():.0%} of variance is explained by both", (6.8, 5.6))
    for i in range(k):
        for j in range(i + 1):
            peak = pair.max() if i != j else first.max()
            shade = SEQ(S[i, j] / peak) if i != j else LinearSegmentedColormap.from_list("o", ["#FDF6EA", PALETTE[1]])(S[i, i] / peak)
            ax.add_patch(FancyBboxPatch((j - .45, i - .45), .9, .9, boxstyle="round,pad=0,rounding_size=.1", fc=shade, ec="none"))
            ax.text(j, i, (f"{names[i]}\n" if i == j else "") + f"{S[i, j]:.2f}", ha="center", va="center", color=ink_on(shade), weight="bold" if i == j or S[i, j] > .05 else "normal")
    ax.set(xlim=(-.5, k - .5), ylim=(k - .5, -.5), yticks=range(1, k), yticklabels=names[1:], xticks=[], aspect="equal")
    bare(ax)
    ax.tick_params(labelcolor=INK)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(0, pair.max()), SEQ), ax, "Second-order index S₂")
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
