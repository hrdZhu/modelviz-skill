"""粒子群寻优轨迹图

在目标函数等高线上展示粒子群从分散到收敛的轨迹。

数据列（data/data.csv，示例为模拟数据）：iteration, particle, x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def objective(x, y):
    """Multi-modal test surface; replace with your own objective."""
    return 3 * (1 - x) ** 2 * np.exp(-x ** 2 - (y + 1) ** 2) - 10 * (x / 5 - x ** 3 - y ** 5) * np.exp(-x ** 2 - y ** 2) - np.exp(-(x + 1) ** 2 - y ** 2) / 3


def demo_data():
    rng = np.random.default_rng(7)
    x, v = rng.uniform(-3, 3, (24, 2)), np.zeros((24, 2))
    best, rows = x.copy(), []
    for t in range(31):
        rows += [[t, i, *p] for i, p in enumerate(x)]
        better = objective(*x.T) < objective(*best.T)
        best[better] = x[better]
        lead = best[objective(*best.T).argmin()]
        v = .68 * v + 1.2 * rng.random((24, 2)) * (best - x) + 1.2 * rng.random((24, 2)) * (lead - x)
        x = np.clip(x + v, -3, 3)
    return pd.DataFrame(rows, columns=["iteration", "particle", "x", "y"]).round(4)


def draw(data):
    last = data["iteration"].max()
    times = [0, last // 6, last // 2, last]
    gx, gy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    z = objective(gx, gy)
    value = objective(data["x"], data["y"])
    win = data.loc[value.idxmin()]
    fig, axes = canvas(f"The swarm gathers at ({win['x']:.2f}, {win['y']:.2f}), f = {value.min():.2f}", "Particles over the objective surface; tails show the previous three moves; star = best found", (7.2, 6.6), nrows=2, ncols=2, sharex=True, sharey=True)
    for ax, t in zip(axes.flat, times):
        ax.contourf(gx, gy, z, 16, cmap=SEQ.reversed(), alpha=.75)
        ax.contour(gx, gy, z, 16, colors="white", linewidths=.5)
        for _, path in data[data["iteration"].between(t - 3, t)].groupby("particle"):
            ax.plot(path["x"], path["y"], color=PALETTE[1], lw=1, alpha=.7)
        here = data[data["iteration"] == t]
        ax.scatter(here["x"], here["y"], s=26, color=PALETTE[1], edgecolor=INK, lw=.6, zorder=3)
        ax.scatter(win["x"], win["y"], marker="*", s=170, color=PALETTE[3], edgecolor="white", zorder=4)
        ax.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3))
        panel(ax, f"Iteration {t}")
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
