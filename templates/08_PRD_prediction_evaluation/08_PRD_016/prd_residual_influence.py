"""残差杠杆影响图

用学生化残差、杠杆值和 Cook 距离识别强影响点。

数据列（data/data.csv，示例为模拟数据）：x1, x2, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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
    rng = np.random.default_rng(16)
    X = rng.normal(size=(70, 2))
    y = 4 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, .8, 70)
    X[3], y[3] = (3.6, 2.8), 1.2
    X[41], y[41] = (-3.1, .4), 1.8
    y[20] += 4
    return pd.DataFrame(np.c_[X, y], columns=["x1", "x2", "y"]).round(3)


def draw(data):
    X = np.c_[np.ones(len(data)), data.drop(columns="y")]
    y = data["y"].to_numpy()
    n, p = X.shape
    hat = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = e @ e / (n - p)
    inner = e / np.sqrt(s2 * (1 - hat))
    t = inner * np.sqrt((n - p - 1) / (n - p - inner ** 2))
    cook = inner ** 2 * hat / (p * (1 - hat))
    bad = cook > 4 / n
    fig, ax = canvas(f"{bad.sum()} observations pull the regression line", f"Marker area = Cook's distance; red exceeds 4/n = {4 / n:.3f}; dashed = 2p/n and ±2", (6.8, 4.9))
    h = np.linspace(.001, hat.max() * 1.12, 300)
    for level in (.1, .5):
        edge = np.sqrt(level * p * (1 - h) / h)
        for sign in (1, -1):
            ax.plot(h, sign * edge, color=PALETTE[1], lw=1, alpha=.8)
        ax.text(h[-1], edge[-1], f" D = {level}", size=8, color=MUTED, va="center")
    ax.axhline(0, color=INK, lw=.8)
    for v in (-2, 2):
        ax.axhline(v, color=MUTED, lw=.9, ls="--")
    ax.axvline(2 * p / n, color=MUTED, lw=.9, ls="--")
    ax.scatter(hat, t, s=26 + 900 * cook, color=np.where(bad, PALETTE[3], PALETTE[0]), alpha=.65, edgecolor="white", zorder=3)
    for i in np.flatnonzero(bad):
        ax.annotate(f"#{i}", (hat[i], t[i]), (0, 0), textcoords="offset points", ha="center", va="center", size=8, weight="bold", zorder=4)
    reach = np.abs(t).max() * 1.2
    ax.set(xlabel="Leverage", ylabel="Studentised residual", ylim=(-reach, reach), xlim=(0, h[-1]))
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
