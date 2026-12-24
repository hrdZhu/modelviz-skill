"""Sobol 一阶与总效应指数图

用 Sobol 一阶与总效应指数及置信区间量化参数对方差的贡献。

数据列（data/data.csv，示例为模拟数据）：parameter, low, high
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    return pd.DataFrame({"parameter": ["Inflow", "Roughness", "Slope", "Width", "Depth", "Leakage"], "low": [80, .02, .0005, 20, 2, 0], "high": [220, .06, .004, 40, 5, .2]})


def model(X):  # replace: rows are samples, columns follow the parameter table
    q, n, s, w, d, leak = X.T
    return q * (1 - leak) * n / (w * np.sqrt(s)) * 3 + .4 * q / (w * d) * 10


def draw(data):
    N, k = 4096, len(data)
    low, span = data["low"].to_numpy(), (data["high"] - data["low"]).to_numpy()
    cube = stats.qmc.Sobol(2 * k, seed=0).random(N)
    A, B = cube[:, :k], cube[:, k:]
    f = lambda U: model(low + U * span)
    fa, fb, mixed = f(A), f(B), []
    for i in range(k):
        C = A.copy()
        C[:, i] = B[:, i]
        mixed.append(f(C))
    mixed = np.array(mixed)

    def indices(i):
        v = np.r_[fa[i], fb[i]].var()
        return (fb[i] * (mixed[:, i] - fa[i])).mean(1) / v, ((fa[i] - mixed[:, i]) ** 2).mean(1) / 2 / v

    first, total = indices(np.arange(N))
    rng = np.random.default_rng(0)
    boot = np.array([indices(rng.integers(0, N, N)) for _ in range(200)])
    band = np.quantile(boot, [.025, .975], axis=0)
    order = total.argsort()
    fig, ax = canvas(f"{data['parameter'][order[-1]]} drives {total[order[-1]]:.0%} of output variance", f"Saltelli design with {N * (k + 2):,} runs; whiskers = 95% bootstrap interval; first-order indices sum to {first.sum():.2f}", (7.6, 4.8))
    y = np.arange(k)
    ax.barh(y, total[order], height=.62, color="#C9DAE8")
    ax.barh(y, first[order], height=.36, color=PALETTE[0])
    for h, idx, color in ((.2, 1, MUTED), (-.0, 0, INK)):
        ax.hlines(y + h, band[0, idx][order], band[1, idx][order], color=color, lw=1.3)
    for i, j in enumerate(order):
        ax.text(band[1, 1][j] + .012, i, f"S₁ {max(first[j], 0):.2f}   Sᴛ {total[j]:.2f}", va="center", size=8.8)
    ax.set(yticks=y, yticklabels=data["parameter"][order], xlabel="Share of output variance", xlim=(0, band[1, 1].max() * 1.35))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(handles=[Patch(color=PALETTE[0], label="first order S₁ (alone)"), Patch(color="#C9DAE8", label="total Sᴛ (with interactions)")], loc="lower right")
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
