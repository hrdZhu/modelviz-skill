"""棒棒糖气泡图

用棒棒糖气泡图展示标准化回归系数或变量效应大小。

数据列（data/data.csv，示例为模拟数据）：Soil moisture, Temperature, Radiation, Wind, Nitrogen, pH, Clay, Slope, Grazing, target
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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(1)
    names = ["Soil moisture", "Temperature", "Radiation", "Wind", "Nitrogen", "pH", "Clay", "Slope", "Grazing"]
    X = rng.normal(size=(160, 9))
    X[:, 2] = .75 * X[:, 1] + .66 * X[:, 2]
    y = X @ [.8, .35, .3, -.12, .5, .05, -.2, -.4, -.65] + rng.normal(0, 1, 160)
    return pd.DataFrame(X, columns=names).assign(target=y).round(4)


def draw(data):
    Z = (data - data.mean()) / data.std()
    X, y = Z.drop(columns="target"), Z["target"].to_numpy()
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ X.T.to_numpy() @ y
    dof = len(y) - X.shape[1] - 1
    s2 = ((y - X.to_numpy() @ beta) ** 2).sum() / dof
    se = np.sqrt(s2 * np.diag(inv))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    order, half = beta.argsort(), stats.t.ppf(.975, dof) * se
    lead = np.abs(beta).argmax()
    fig, ax = canvas(f"{X.columns[lead]} has the largest standardised effect", "Stem = β from multiple regression, thin line = 95% interval, bubble area = −log10 p; grey = not significant", (7.4, 4.9))
    for i, j in enumerate(order):
        color = "#A9B4BE" if p[j] > .05 else PALETTE[0] if beta[j] > 0 else PALETTE[3]
        size = 60 + 34 * min(-np.log10(p[j]), 14)
        ax.plot([0, beta[j]], [i, i], color=color, lw=3, solid_capstyle="round")
        ax.plot([beta[j] - half[j], beta[j] + half[j]], [i, i], color=INK, lw=1)
        ax.scatter(beta[j], i, s=size, color=color, edgecolor="white", lw=1.4, zorder=3)
        right = beta[j] > 0
        ax.text(beta[j] + (half[j] + .035) * (1 if right else -1), i, f"{beta[j]:+.2f}{stars(p[j])}", va="center", ha="left" if right else "right", weight="bold")
    ax.axvline(0, color=INK, lw=1)
    reach = (np.abs(beta) + half).max() + .16
    ax.set(yticks=range(len(order)), yticklabels=X.columns[order], xlim=(-reach, reach), xlabel="Standardised coefficient β")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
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
