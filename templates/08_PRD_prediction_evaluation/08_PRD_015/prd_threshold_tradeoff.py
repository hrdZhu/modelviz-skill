"""分类阈值权衡图

展示精确率、召回率、F1 与期望成本随分类阈值的变化。

数据列（data/data.csv，示例为模拟数据）：label, probability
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
    rng = np.random.default_rng(15)
    y = rng.binomial(1, .25, 1500)
    return pd.DataFrame({"label": y, "probability": 1 / (1 + np.exp(-(rng.normal(-1.3, 1, 1500) + 2.2 * y)))}).round(5)


def draw(data):
    miss_cost, alarm_cost = 5, 1
    y, s = data["label"].to_numpy(bool), data["probability"].to_numpy()
    cut = np.linspace(.01, .97, 193)
    flag = s[:, None] >= cut
    tp, fp, fn = (flag & y[:, None]).sum(0), (flag & ~y[:, None]).sum(0), (~flag & y[:, None]).sum(0)
    precision, recall = tp / np.maximum(tp + fp, 1), tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    cost = (miss_cost * fn + alarm_cost * fp) / len(y)
    a, b = f1.argmax(), cost.argmin()
    fig, (top, low) = canvas(f"Costs favour a threshold of {cut[b]:.2f}, not {cut[a]:.2f}", f"A missed case costs {miss_cost}× a false alarm; F1 ignores that asymmetry", (6.8, 5.4), nrows=2, sharex=True, height_ratios=[1.5, 1])
    for v, name, color in ((precision, "Precision", PALETTE[0]), (recall, "Recall", PALETTE[2]), (f1, "F1", PALETTE[1])):
        top.plot(cut, v, color=color, label=name)
    top.scatter(cut[a], f1[a], s=70, color=PALETTE[1], edgecolor="white", zorder=3)
    top.set(ylabel="Score", ylim=(0, 1.02))
    top.legend(ncols=3, loc="lower center")
    low.plot(cut, cost, color=PALETTE[3], lw=2.2)
    low.fill_between(cut, cost, cost.min(), where=cost <= cost.min() * 1.1, color=PALETTE[3], alpha=.2, lw=0)
    low.scatter(cut[b], cost[b], s=70, color=PALETTE[3], edgecolor="white", zorder=3)
    low.set(xlabel="Decision threshold (shaded = within 10% of minimum cost)", ylabel="Cost per case", xlim=(0, 1))
    for ax in (top, low):
        ax.axvline(cut[a], color=PALETTE[1], lw=1, ls=":")
        ax.axvline(cut[b], color=PALETTE[3], lw=1, ls=":")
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
