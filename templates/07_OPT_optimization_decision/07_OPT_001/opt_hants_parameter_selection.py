"""HANTS最佳参数选择

用拟合散点和回归指标评估 HANTS 时间序列重建的最佳参数组合。

数据列（data/data.csv，示例为模拟数据）：year, day, ndvi
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def cloud(ax, x, y, color, scale=2.0):
    """Covariance ellipse at ``scale`` standard deviations."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = vectors @ (scale * np.sqrt(values)[:, None] * np.array([np.cos(turn), np.sin(turn)]))
    ax.fill(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, alpha=0.12, lw=0)
    ax.plot(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, lw=1.1)


def demo_data():
    rng = np.random.default_rng(1)
    day = np.arange(1, 366, 8)
    rows = []
    for year in range(2020, 2025):
        w = 2 * np.pi * day / 365
        clean = .42 - .22 * np.cos(w - .3) + .07 * np.sin(2 * w) + .03 * np.cos(3 * w)
        cloud = (rng.random(len(day)) < .2) * rng.uniform(.1, .35, len(day))
        rows += [[year, d, v] for d, v in zip(day, clean + rng.normal(0, .018, len(day)) - cloud)]
    return pd.DataFrame(rows, columns=["year", "day", "ndvi"]).round(4)


def hants(day, value, harmonics, tolerance, low=True):
    """Harmonic least squares that repeatedly rejects points lying below the curve."""
    w = 2 * np.pi * day[:, None] * np.arange(1, harmonics + 1) / 365
    A = np.c_[np.ones(len(day)), np.cos(w), np.sin(w)]
    keep = np.isfinite(value)
    for _ in range(30):
        fitted = A @ np.linalg.lstsq(A[keep], value[keep], rcond=None)[0]
        gap = np.where(keep, fitted - value if low else value - fitted, -np.inf)
        if gap.max() <= tolerance or keep.sum() <= A.shape[1] + 5:
            break
        keep[gap >= max(tolerance, gap.max() / 2)] = False
    return fitted, keep


def draw(data):
    orders, tolerances = np.arange(1, 7), np.array([.02, .03, .05, .08, .12, .2])
    score, fits = np.zeros((len(orders), len(tolerances))), {}
    for i, h in enumerate(orders):
        for j, tol in enumerate(tolerances):
            pieces = []
            for _, part in data.groupby("year"):
                fit, keep = hants(part["day"].to_numpy(), part["ndvi"].to_numpy(), h, tol)
                pieces.append((part["day"].to_numpy(), part["ndvi"].to_numpy(), fit, keep))
            seen, fit, keep = (np.concatenate([p[k] for p in pieces]) for k in (1, 2, 3))
            n, k = keep.sum(), len(pieces) * (2 * h + 1)
            score[i, j] = np.sqrt(((seen - fit)[keep] ** 2).sum() / max(n - k, 1)) + .05 * (1 - keep.mean())
            fits[i, j] = pieces
    bi, bj = np.unravel_index(score.argmin(), score.shape)
    pieces = fits[bi, bj]
    seen, fit, keep = (np.concatenate([p[k] for p in pieces]) for k in (1, 2, 3))
    fig, ax = canvas(f"Best setting: {orders[bi]} harmonics, tolerance {tolerances[bj]:g}", "Score = residual error with penalties for complexity and rejected points; lower is better", (9, 5.4), mosaic="hs;tt", height_ratios=[1.35, 1], width_ratios=[1.35, 1])
    mesh = ax["h"].imshow(score, cmap=SEQ.reversed(), aspect="auto")
    ax["h"].set(xticks=range(len(tolerances)), xticklabels=tolerances, yticks=range(len(orders)), yticklabels=orders, xlabel="Fit error tolerance", ylabel="Harmonics")
    ax["h"].add_patch(Rectangle((bj - .5, bi - .5), 1, 1, fill=False, ec=PALETTE[1], lw=3))
    bare(ax["h"])
    panel(ax["h"], "a  Parameter grid")
    scale_bar(fig, mesh, ax["h"], "Score")
    ax["s"].plot([0, 1], [0, 1], color=INK, lw=1)
    ax["s"].scatter(seen[~keep], fit[~keep], s=16, marker="x", color=PALETTE[3], lw=1, label="Rejected (cloud)")
    ax["s"].scatter(seen[keep], fit[keep], s=12, color=PALETTE[0], alpha=.6, lw=0, label=f"Kept, R² = {r2_score(seen[keep], fit[keep]):.3f}")
    ax["s"].set(xlabel="Observed", ylabel="Reconstructed", xlim=(np.nanmin(seen) - .03, np.nanmax(seen) + .03), ylim=(fit.min() - .05, fit.max() + .05))
    ax["s"].legend(loc="lower right")
    panel(ax["s"], "b  Fit at the optimum")
    for (year, _), (day, value, line, ok) in zip(data.groupby("year"), pieces):
        x = year + day / 365
        ax["t"].plot(x, line, color=PALETTE[2], lw=2)
        ax["t"].scatter(x[ok], value[ok], s=9, color=PALETTE[0], lw=0)
        ax["t"].scatter(x[~ok], value[~ok], s=14, marker="x", color=PALETTE[3], lw=1)
    ax["t"].set(ylabel="NDVI", xlabel="Year")
    panel(ax["t"], "c  Reconstructed series")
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
