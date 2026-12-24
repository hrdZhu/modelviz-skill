"""回归误差特征曲线 REC

用误差容忍度—准确率曲线比较回归模型整体表现。

数据列（data/data.csv，示例为模拟数据）：actual, Mean baseline, Linear, Forest, Boosting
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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(27)
    y = rng.normal(50, 14, 400)
    return pd.DataFrame({"actual": y, "Mean baseline": np.full(400, y.mean()), "Linear": y + rng.normal(0, 7, 400), "Forest": y + rng.laplace(0, 3.6, 400), "Boosting": y + rng.laplace(0, 2.5, 400)}).round(3)


def draw(data):
    error = data.drop(columns="actual").sub(data["actual"], axis=0).abs()
    top, tol = np.quantile(error.iloc[:, 0], .9), 5
    grid = np.linspace(0, top, 400)
    curve = {m: (error[m].to_numpy()[:, None] <= grid).mean(0) for m in error}
    area = {m: ((c[1:] + c[:-1]) / 2).mean() for m, c in curve.items()}
    best = max(area, key=area.get)
    fig, ax = canvas(f"{best} is within ±{tol} units for {(error[best] <= tol).mean():.0%} of cases", "Share of predictions inside each error tolerance; AOC = normalised area over the curve", (6.8, 4.7))
    for i, (m, c) in enumerate(curve.items()):
        color = MUTED if i == 0 else PALETTE[i - 1]
        ax.plot(grid, c, color=color, lw=2.8 if m == best else 1.7, ls="--" if i == 0 else "-", label=f"{m}  AOC = {1 - area[m]:.2f}")
        ax.scatter(tol, (error[m] <= tol).mean(), s=44, color=color, edgecolor="white", zorder=3)
    ax.axvline(tol, color=INK, lw=1, ls=":")
    ax.set(xlabel="Error tolerance", ylabel="Share of predictions", xlim=(0, top), ylim=(0, 1.01))
    ax.legend(loc="lower right")
    ax.grid(axis="y")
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
