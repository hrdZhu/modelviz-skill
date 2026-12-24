"""突变点检测图

用最优分段检测时间序列均值突变并标注各阶段水平。

数据列（data/data.csv，示例为模拟数据）：year, runoff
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(11)
    level = np.r_[np.full(24, 310), np.full(19, 262), np.full(22, 295)]
    return pd.DataFrame({"year": 1959 + np.arange(65), "runoff": level + rng.normal(0, 17, 65)}).round(1)


def draw(data):
    least, x, y, n = 6, data["year"].to_numpy(), data["runoff"].to_numpy(), len(data)
    a, b = np.r_[0, y.cumsum()], np.r_[0, (y ** 2).cumsum()]
    sse = lambda i, j: b[j] - b[i] - (a[j] - a[i]) ** 2 / (j - i)
    noise = (np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) * 1.4826) ** 2 / 2
    cost, back = np.r_[0, np.full(n, np.inf)], np.zeros(n + 1, int)
    for j in range(least, n + 1):  # exact penalised segmentation by dynamic programming
        options = [(cost[i] + sse(i, j) + 3 * noise * np.log(n), i) for i in range(0, j - least + 1) if np.isfinite(cost[i])]
        cost[j], back[j] = min(options)
    cuts = [n]
    while cuts[0]:
        cuts.insert(0, int(back[cuts[0]]))
    fig, (ax, low) = canvas(f"Runoff shifted in {' and '.join(str(x[c]) for c in cuts[1:-1])}", "Optimal segmentation with a BIC-type penalty; band = ± 1 s.d. within a stage; lower panel = cumulative departure from the mean", (8.6, 5), nrows=2, sharex=True, height_ratios=[2, 1])
    ax.plot(x, y, color="#9FB0BF", lw=1.2, marker="o", ms=4, mec="white")
    before = None
    for k, (i, j) in enumerate(zip(cuts[:-1], cuts[1:])):
        m, s = y[i:j].mean(), y[i:j].std(ddof=1)
        ax.fill_between([x[i] - .5, x[j - 1] + .5], m - s, m + s, color=PALETTE[k], alpha=.17, lw=0)
        ax.plot([x[i] - .5, x[j - 1] + .5], [m, m], color=PALETTE[k], lw=3)
        change = "" if before is None else f" ({m / before - 1:+.0%})"
        ax.text((x[i] + x[j - 1]) / 2, y.max() * 1.03, f"{m:.0f} mm{change}", ha="center", weight="bold", color=PALETTE[k])
        before = m
    dev = np.cumsum(y - y.mean())
    low.fill_between(x, dev, color="#CBD7E0", lw=0)
    low.plot(x, dev, color=INK, lw=1.5)
    for c in cuts[1:-1]:
        for v in (ax, low):
            v.axvline(x[c] - .5, color=PALETTE[3], lw=1.4, ls="--")
    ax.set(ylabel="Annual runoff, mm", ylim=(None, y.max() * 1.09))
    low.set(xlabel="Year", ylabel="Cumulative\ndeparture, mm", xlim=(x[0] - .5, x[-1] + .5))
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
