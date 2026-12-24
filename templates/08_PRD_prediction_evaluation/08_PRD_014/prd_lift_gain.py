"""累计增益与提升图

用累计增益曲线和分组提升度衡量模型的排序营销价值。

数据列（data/data.csv，示例为模拟数据）：response, score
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
    rng = np.random.default_rng(14)
    y = rng.binomial(1, .12, 4000)
    return pd.DataFrame({"response": y, "score": (rng.normal(size=4000) + 1.35 * y)}).round(4)


def draw(data):
    y = data.sort_values("score", ascending=False)["response"].to_numpy()
    n, total = len(y), y.sum()
    x, gain = np.arange(n + 1) / n, np.r_[0, y.cumsum()] / total
    cut = int(.2 * n)
    fig, (left, right) = canvas(f"Contacting 20% of customers reaches {gain[cut]:.0%} of buyers", "Cumulative gain against random and perfect targeting; lift by score decile", (8.8, 4.5), ncols=2)
    left.fill_between(x, x, gain, color=PALETTE[0], alpha=.14, lw=0)
    left.plot(x, gain, color=PALETTE[0], lw=2.4, label="Model")
    left.plot([0, total / n, 1], [0, 1, 1], color=PALETTE[2], lw=1.2, ls=":", label="Perfect")
    left.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Random")
    left.plot([.2, .2, 0], [0, gain[cut], gain[cut]], color=PALETTE[3], lw=1.1)
    left.scatter(.2, gain[cut], s=70, color=PALETTE[3], edgecolor="white", zorder=3)
    left.set(xlabel="Share of customers contacted", ylabel="Share of buyers reached", xlim=(0, 1), ylim=(0, 1.01))
    left.legend(loc="lower right")
    lift = np.array([v.mean() for v in np.array_split(y, 10)]) / y.mean()
    right.bar(range(1, 11), lift, width=.76, color=np.where(lift > 1, PALETTE[0], "#C5D0DA"))
    right.axhline(1, color=INK, lw=1, ls="--")
    for i, v in enumerate(lift):
        right.text(i + 1, v + .06, f"{v:.1f}", ha="center", size=8.5)
    right.set(xlabel="Score decile (1 = highest)", ylabel="Lift", xticks=range(1, 11))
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
