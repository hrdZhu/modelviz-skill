"""贝叶斯优化过程图

展示高斯过程代理模型、置信带与采集函数。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    x = np.array([.4, 1.5, 3.1, 4.4, 6.2, 7.6, 9.3])
    return pd.DataFrame({"x": x, "y": (np.sin(x) + .45 * np.sin(3.1 * x) + .08 * x).round(4)})


def draw(data):
    X, y = data[["x"]].to_numpy(float), data["y"].to_numpy(float)
    grid = np.linspace(0, 10, 500)[:, None]
    model = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0, (.3, 3)), alpha=1e-6, normalize_y=True).fit(X, y)
    mu, sd = model.predict(grid, return_std=True)
    gain = mu - y.max() - .01
    z = gain / np.maximum(sd, 1e-9)
    ei = np.maximum(gain * stats.norm.cdf(z) + sd * stats.norm.pdf(z), 0)
    k, x = ei.argmax(), grid[:, 0]
    fig, (top, low) = canvas(f"Sample next at x = {x[k]:.2f}", "Gaussian-process surrogate with 50/80/95% bands; the lower panel is expected improvement", (7.2, 5.2), nrows=2, sharex=True, height_ratios=[2.6, 1])
    for q in (.95, .8, .5):
        half = stats.norm.ppf((1 + q) / 2) * sd
        top.fill_between(x, mu - half, mu + half, color=PALETTE[0], alpha=.13, lw=0)
    top.plot(x, mu, color=PALETTE[0], label="Surrogate mean")
    top.scatter(X, y, s=52, color=INK, edgecolor="white", zorder=3, label="Evaluated")
    top.axhline(y.max(), color=MUTED, lw=.9, ls="--")
    top.text(10, y.max() + .06, "best so far", ha="right", color=MUTED, size=8.5)
    top.set_ylabel("Objective")
    top.legend(loc="lower left", ncols=2)
    low.fill_between(x, ei, color=PALETTE[1], alpha=.45, lw=0)
    low.plot(x, ei, color=PALETTE[1])
    low.scatter(x[k], ei[k], marker="v", s=90, color=PALETTE[3], edgecolor="white", zorder=3)
    for ax in (top, low):
        ax.axvline(x[k], color=PALETTE[3], lw=1.2, ls=":")
    low.set(xlabel="x", ylabel="Expected improvement", ylim=(0, None), xlim=(0, 10), yticks=[])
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
