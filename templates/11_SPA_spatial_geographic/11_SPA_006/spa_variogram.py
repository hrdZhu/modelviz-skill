"""变差函数拟合图

用经验变差函数散点与理论模型曲线描述空间自相关尺度。

数据列（data/data.csv，示例为模拟数据）：x, y, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist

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
    rng = np.random.default_rng(6)
    P = rng.uniform(0, 100, (170, 2))
    C = 4 * np.exp(-cdist(P / [1.5, .8], P / [1.5, .8]) / 14) + .6 * np.eye(170)
    return pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "value": 10 + np.linalg.cholesky(C) @ rng.normal(size=170)}).round(3)


def draw(data):
    P, v = data[["x", "y"]].to_numpy(), data["value"].to_numpy()
    i, j = np.triu_indices(len(v), 1)
    d, half = np.hypot(*(P[i] - P[j]).T), .5 * (v[i] - v[j]) ** 2
    angle = np.degrees(np.arctan2(P[i, 1] - P[j, 1], P[i, 0] - P[j, 0])) % 180
    models = {"Spherical": lambda h, c0, c, a: c0 + c * np.where(h < a, 1.5 * h / a - .5 * (h / a) ** 3, 1), "Exponential": lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * h / a)), "Gaussian": lambda h, c0, c, a: c0 + c * (1 - np.exp(-3 * (h / a) ** 2))}
    edge = np.linspace(0, d.max() / 2, 16)

    def bins(keep):
        s = np.digitize(d[keep], edge)
        out = [(d[keep][s == k].mean(), half[keep][s == k].mean(), (s == k).sum()) for k in range(1, 16) if (s == k).sum() > 15]
        return np.array(out).T

    lag, gam, cnt = bins(np.ones(len(d), bool))
    fits = {}
    for name, f in models.items():
        par = curve_fit(f, lag, gam, [.1, v.var(), 40], sigma=1 / np.sqrt(cnt), bounds=(0, [v.var(), 5 * v.var(), 3 * d.max()]))[0]
        fits[name] = par, (cnt * (gam - f(lag, *par)) ** 2).sum() / cnt.sum()
    best = min(fits, key=lambda k: fits[k][1])
    (c0, c, a), grid = fits[best][0], np.linspace(.01, edge[-1], 300)
    fig, (ax, side) = canvas(f"Values are spatially related up to about {a:.0f} km", f"{best} model fits best: nugget {c0:.2f}, sill {c0 + c:.2f}, nugget share {c0 / (c0 + c):.0%}; marker area = number of pairs", (9.2, 4.6), ncols=2, sharey=True, width_ratios=[1.4, 1])
    ax.axhline(v.var(), color=MUTED, lw=1, ls=":")
    ax.text(grid[-1], v.var(), "sample variance", ha="right", va="bottom", size=8, color=MUTED)
    for name, color in zip(models, (PALETTE[1], PALETTE[2], PALETTE[4])):
        ax.plot(grid, models[name](grid, *fits[name][0]), color=PALETTE[0] if name == best else color, lw=2.8 if name == best else 1.2, ls="-" if name == best else "--", label=name)
    ax.scatter(lag, gam, s=cnt / cnt.max() * 130 + 15, color="white", edgecolor=INK, lw=1.4, zorder=3)
    if a < grid[-1]:
        ax.plot([a, a], [0, models[best](np.array([a]), c0, c, a)[0]], color=PALETTE[3], lw=1.4)
        ax.text(a, .1, "range ", color=PALETTE[3], weight="bold", ha="right")
    ax.set(xlabel="Separation distance, km", ylabel="Semivariance", ylim=(0, None), xlim=(0, grid[-1] * 1.02))
    ax.legend(loc="upper left")
    for k, (centre, text) in enumerate(((0, "east–west"), (90, "north–south"))):
        near = np.abs((angle - centre + 90) % 180 - 90) < 25
        x, g, _ = bins(near)
        side.plot(x, g, color=PALETTE[[0, 3][k]], marker="o", mec="white", ms=6, label=text)
    side.set_xlabel("Separation distance, km")
    side.legend(loc="lower right")
    panel(side, "Direction (± 25°)")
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
