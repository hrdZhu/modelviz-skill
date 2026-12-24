"""概率校准曲线图

用可靠性曲线、预测概率分布和 Brier 分数评价概率可信度。

数据列（data/data.csv，示例为模拟数据）：label, Raw boosting, Calibrated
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
    rng = np.random.default_rng(13)
    z = rng.normal(-.3, 1.4, 3000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return pd.DataFrame({"label": y, "Raw boosting": 1 / (1 + np.exp(-2.3 * z)), "Calibrated": 1 / (1 + np.exp(-(1.03 * z + rng.normal(0, .15, 3000))))}).round(5)


def draw(data):
    y, models = data["label"].to_numpy(), data.columns[1:]
    brier = {m: ((data[m] - y) ** 2).mean() for m in models}
    fig, (ax, low) = canvas("Calibration removes the over-confidence", "Observed frequency per tenth of predicted probability, 95% Wilson intervals; lower panel = score counts", (6.2, 6.2), nrows=2, height_ratios=[3, 1], sharex=True)
    ax.fill_between([0, 1], [0, 1], [0, 0], color="#F3F6F8", lw=0)
    ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    ax.text(.8, .3, "over-forecast", color=MUTED, ha="center", style="italic")
    ax.text(.2, .72, "under-forecast", color=MUTED, ha="center", style="italic")
    edge = np.linspace(0, 1, 11)
    for i, m in enumerate(models):
        slot = np.clip(np.digitize(data[m], edge) - 1, 0, 9)
        n = np.bincount(slot, minlength=10)
        ok = n > 5
        k = np.bincount(slot, y, 10)[ok]
        x = np.bincount(slot, data[m], 10)[ok] / n[ok]
        n, p = n[ok], k / n[ok]
        mid = (p + 1.92 / n) / (1 + 3.84 / n)
        half = 1.96 * np.sqrt(p * (1 - p) / n + .9604 / n ** 2) / (1 + 3.84 / n)
        color = PALETTE[[3, 0, 2][i % 3]]
        ax.vlines(x, mid - half, mid + half, color=color, lw=1.5)
        ax.plot(x, p, color=color, marker="o", mec="white", ms=7, label=f"{m}  Brier = {brier[m]:.3f}")
        low.hist(data[m], 40, histtype="step", color=color, lw=1.5)
    ax.set(ylabel="Observed frequency", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    low.set(xlabel="Predicted probability", ylabel="Cases")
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
