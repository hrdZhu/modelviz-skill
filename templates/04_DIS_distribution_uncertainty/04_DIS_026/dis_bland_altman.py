"""Bland-Altman 一致性图

用差值-均值图评价两种测量方法的一致性与偏倚。

数据列（data/data.csv，示例为模拟数据）：reference, device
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


def demo_data():
    rng = np.random.default_rng(26)
    truth = rng.uniform(70, 180, 85)
    return pd.DataFrame({"reference": truth + rng.normal(0, 3, 85), "device": truth + 2.6 + rng.normal(0, 4.5, 85)}).round(1)


def draw(data):
    a, b = data.iloc[:, 0], data.iloc[:, 1]
    mid, gap = (a + b) / 2, b - a
    bias, sd, n = gap.mean(), gap.std(), len(gap)
    lines = {"+1.96 SD": bias + 1.96 * sd, "Bias": bias, "−1.96 SD": bias - 1.96 * sd}
    half = stats.t.ppf(.975, n - 1) * np.array([np.sqrt(3 / n), np.sqrt(1 / n), np.sqrt(3 / n)]) * sd
    out = (gap > lines["+1.96 SD"]) | (gap < lines["−1.96 SD"])
    fig, ax = canvas(f"The device reads {bias:.1f} mmHg higher on average", f"{(~out).mean():.0%} of pairs fall within the limits of agreement; bands = 95% CI of each line", (7, 4.6))
    for (name, y), h, color in zip(lines.items(), half, (PALETTE[3], PALETTE[0], PALETTE[3])):
        ax.axhspan(y - h, y + h, color=color, alpha=.12, lw=0)
        ax.axhline(y, color=color, lw=1.5, ls="-" if name == "Bias" else "--")
        ax.text(1.01, y, f"{name}\n{y:+.1f}", transform=ax.get_yaxis_transform(), va="center", size=8.5, color=color)
    ax.axhline(0, color=INK, lw=.8, ls=":")
    ax.scatter(mid, gap, s=26, color=np.where(out, PALETTE[3], INK), alpha=.75, lw=0, zorder=3)
    ax.set(xlabel="Mean of the two methods, mmHg", ylabel="Device − reference, mmHg")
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
