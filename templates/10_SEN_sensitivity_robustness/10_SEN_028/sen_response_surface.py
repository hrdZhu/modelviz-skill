"""响应曲面图 RSM

用三维曲面和投影等高线展示两因素二次响应模型。

数据列（data/data.csv，示例为模拟数据）：Temperature, °C, Dose, g/L, Yield, %
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import r2_score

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


def demo_data():
    rng = np.random.default_rng(19)
    a = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414]] + [[0, 0]] * 5)
    t, c = 60 + 10 * a[:, 0], 5 + 1.5 * a[:, 1]
    y = 88 + 3.2 * a[:, 0] + 2.1 * a[:, 1] - 5 * a[:, 0] ** 2 - 4 * a[:, 1] ** 2 - 2.6 * a[:, 0] * a[:, 1] + rng.normal(0, .5, 13)
    return pd.DataFrame({"Temperature, °C": t, "Dose, g/L": c, "Yield, %": y}).round(3)


def draw(data):
    P, y = data.iloc[:, :2].to_numpy(), data.iloc[:, 2].to_numpy()
    mid, unit = P.mean(0), P.std(0)
    basis = lambda Q: (lambda u, v: np.c_[np.ones(len(u)), u, v, u * v, u * u, v * v])(*((Q - mid) / unit).T)
    beta = np.linalg.lstsq(basis(P), y, rcond=None)[0]
    H = np.array([[2 * beta[4], beta[3]], [beta[3], 2 * beta[5]]])
    best = mid + unit * np.linalg.solve(H, -beta[1:3])
    low, high = P.min(0), P.max(0)
    gx, gy = np.meshgrid(*(np.linspace(low[k], high[k], 60) for k in (0, 1)))
    z = (basis(np.c_[gx.ravel(), gy.ravel()]) @ beta).reshape(gx.shape)
    peak = (basis(best[None]) @ beta)[0]
    fig, ax = canvas(f"Best yield {peak:.1f}% at {best[0]:.0f} °C and {best[1]:.1f} g/L", f"Second-order response surface from a central composite design, R² = {r2_score(y, basis(P) @ beta):.3f}; dots = trials", (7, 5.8), subplot_kw={"projection": "3d"})
    floor = z.min() - .45 * np.ptp(z)
    ax.contourf(gx, gy, z, 12, zdir="z", offset=floor, cmap=SEQ, alpha=.75)
    ax.plot_surface(gx, gy, z, cmap=SEQ, rstride=2, cstride=2, lw=.25, edgecolor="white", alpha=.93)
    ax.scatter(P[:, 0], P[:, 1], y, s=26, color=PALETTE[1], edgecolor="white", depthshade=False, zorder=9)
    ax.plot([best[0]] * 2, [best[1]] * 2, [floor, peak], color=PALETTE[3], lw=1.6, zorder=10)
    ax.scatter(*best, floor, marker="x", s=60, color=PALETTE[3], zorder=10)
    ax.set(xlabel=data.columns[0], ylabel=data.columns[1], zlabel=data.columns[2], zlim=(floor, max(z.max(), y.max())))
    ax.view_init(24, -128)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#F7F9FA")
        axis._axinfo["grid"].update(color=HAIR)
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
