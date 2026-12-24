"""克里金插值与方差图

用普通克里金给出空间插值面及其预测标准差。

数据列（data/data.csv，示例为模拟数据）：x, y, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(5)
    P = rng.uniform(0, 100, (75, 2)) * [1, .7]
    C = 9 * np.exp(-cdist(P, P) / 11) + .3 * np.eye(75)
    return pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "value": 24 + np.linalg.cholesky(C) @ rng.normal(size=75)}).round(3)


def draw(data):
    P, v, n = data[["x", "y"]].to_numpy(), data["value"].to_numpy(), len(data)
    D, pair = cdist(P, P), np.triu_indices(n, 1)
    model = lambda h, nug, sill, a: nug + sill * (1 - np.exp(-h / a))
    edge = np.linspace(0, D.max() / 2, 13)
    slot, half = np.digitize(D[pair], edge), .5 * np.subtract.outer(v, v)[pair] ** 2
    ok = [i for i in range(1, 13) if (slot == i).sum() > 5]
    lag, gam, cnt = (np.array([f(slot == i) for i in ok]) for f in (lambda s: D[pair][s].mean(), lambda s: half[s].mean(), np.sum))
    fit, _ = curve_fit(model, lag, gam, [.1, v.var(), D.max() / 10], sigma=1 / np.sqrt(cnt), bounds=(0, [v.var(), 2 * v.var(), D.max() / 3]))
    A = np.ones((n + 1, n + 1))
    A[:n, :n], A[n, n] = np.where(np.eye(n, dtype=bool), 0, model(D, *fit)), 0
    inv = np.linalg.inv(A)

    def krige(Q):
        b = np.c_[model(cdist(Q, P), *fit), np.ones(len(Q))]
        w = b @ inv
        return w[:, :n] @ v, np.sqrt(np.maximum((w * b).sum(1), 0))

    gx, gy = np.meshgrid(np.linspace(P[:, 0].min(), P[:, 0].max(), 110), np.linspace(P[:, 1].min(), P[:, 1].max(), 80))
    mean, sd = (f.reshape(gx.shape) for f in krige(np.c_[gx.ravel(), gy.ravel()]))
    miss = -(inv[:n, :n] @ v) / np.diag(inv)[:n]  # leave-one-out residuals
    fig, axes = canvas("Prediction is most uncertain away from the stations", f"Ordinary kriging, exponential variogram: range {3 * fit[2]:.0f}, sill {fit[:2].sum():.1f}; leave-one-out RMSE = {np.sqrt((miss ** 2).mean()):.2f}", (10, 4.4), ncols=2, sharey=True)
    for ax, f, cmap, text, label in ((axes[0], mean, SEQ, "Kriged temperature", "°C"), (axes[1], sd, LinearSegmentedColormap.from_list("w", ["#FFFBF3", PALETTE[1], "#7A4A09"]), "Prediction standard deviation", "°C")):
        mesh = ax.contourf(gx, gy, f, 14, cmap=cmap)
        ax.contour(gx, gy, f, 7, colors="white", linewidths=.6)
        ax.scatter(*P.T, c=v if f is mean else "white", cmap=SEQ if f is mean else None, vmin=mean.min() if f is mean else None, vmax=mean.max() if f is mean else None, s=24, edgecolor=INK, lw=.7)
        ax.set(xlabel="x, km", aspect="equal")
        ax.spines[:].set_visible(False)
        panel(ax, text)
        scale_bar(fig, mesh, ax, label)
    axes[0].set_ylabel("y, km")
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
