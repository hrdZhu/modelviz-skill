"""敏感性指数收敛图

展示敏感性指数随样本量增加的收敛过程与置信带。

数据列（data/data.csv，示例为模拟数据）：parameter, low, high
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    return pd.DataFrame({"parameter": ["Emission", "Diffusion", "Wind", "Decay"], "low": [.5, .1, 1, .01], "high": [2, 1, 6, .2]})


def model(X):  # replace: rows are samples, columns follow the parameter table
    q, d, u, k = X.T
    return q / (u ** .6 * d ** .4) * np.exp(-3 * k)


def draw(data):
    k, size = len(data), 2 ** np.arange(5, 14)
    low, span = data["low"].to_numpy(), (data["high"] - data["low"]).to_numpy()
    runs = []
    for seed in range(24):
        cube = stats.qmc.Sobol(2 * k, seed=seed).random(size[-1])
        A, B = low + cube[:, :k] * span, low + cube[:, k:] * span
        fa, diff = model(A), []
        for i in range(k):
            C = A.copy()
            C[:, i] = B[:, i]
            diff.append((fa - model(C)) ** 2)
        runs.append([[d[:n].mean() / 2 / fa[:n].var() for n in size] for d in diff])
    runs = np.array(runs)
    middle, band = np.median(runs, 0), np.quantile(runs, [.05, .95], axis=0)
    width = (band[1] - band[0]).max(0)
    ready = np.flatnonzero(width < .05)
    enough = size[ready[0]] if len(ready) else size[-1]
    fig, (ax, side) = canvas(f"{enough:,} base samples are enough for stable indices", "Total-effect index over 24 scrambled Sobol sequences; band = 5th to 95th percentile", (8.6, 4.5), ncols=2, width_ratios=[1.7, 1])
    for i in range(k):
        ax.fill_between(size, *band[:, i], color=PALETTE[i], alpha=.2, lw=0)
        ax.plot(size, middle[i], color=PALETTE[i], marker="o", ms=5, mec="white")
        ax.text(size[-1] * 1.18, middle[i, -1], f"{data['parameter'][i]} {middle[i, -1]:.2f}", va="center", weight="bold", size=8.8)
    ax.axvline(enough, color=INK, lw=1, ls=":")
    ax.set(xlabel="Base sample size N", ylabel="Total-effect index", xlim=(size[0], size[-1] * 5))
    ax.set_xscale("log", base=2)
    ax.set_xticks(size[::2], [f"{v:,}" for v in size[::2]])
    side.plot(size, width, color=PALETTE[0], marker="o", mec="white")
    side.axhline(.05, color=PALETTE[3], lw=1.3, ls="--")
    side.text(size[0], .052, "tolerance 0.05", color=PALETTE[3], size=8, va="bottom")
    side.axvline(enough, color=INK, lw=1, ls=":")
    side.set(yscale="log", xlabel="Base sample size N", ylabel="Widest band")
    side.set_xscale("log", base=2)
    side.set_xticks(size[::2], [f"{v:,}" for v in size[::2]], rotation=30)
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
