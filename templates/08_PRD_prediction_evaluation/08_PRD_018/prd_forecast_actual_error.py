"""预测—实测时序误差图

上下布局展示预测与实测曲线及逐时误差条。

数据列（data/data.csv，示例为模拟数据）：hour, actual, predicted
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
    rng = np.random.default_rng(18)
    h = np.arange(168)
    y = 420 + 130 * np.sin((h - 8) / 24 * 2 * np.pi) + 40 * np.sin(h / 24 * 4 * np.pi) - 55 * (h // 24 >= 5) + rng.normal(0, 12, 168)
    p = y + rng.normal(0, 14, 168) + 48 * np.exp(-((h - 92) / 5) ** 2)
    return pd.DataFrame({"hour": h, "actual": y, "predicted": p}).round(1)


def draw(data):
    e = data["predicted"] - data["actual"]
    mape = (e / data["actual"]).abs().mean()
    limit = 2 * e.std()
    big = e.abs() > limit
    fig, (top, low) = canvas(f"Mean absolute percentage error is {mape:.1%}", f"RMSE = {np.sqrt((e ** 2).mean()):.1f} MW; red marks errors beyond two standard deviations", (8.2, 4.9), nrows=2, sharex=True, height_ratios=[2.3, 1])
    top.fill_between(data["hour"], data["actual"], data["predicted"], color=PALETTE[1], alpha=.4, lw=0)
    top.plot(data["hour"], data["actual"], color=INK, lw=1.7, label="Actual")
    top.plot(data["hour"], data["predicted"], color=PALETTE[0], lw=1.5, label="Predicted")
    top.set_ylabel("Load, MW")
    top.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    low.bar(data["hour"], e, width=1, color=np.where(big, PALETTE[3], "#AEBFCD"))
    low.axhspan(-limit, limit, color="#F2F5F7", lw=0, zorder=0)
    low.axhline(0, color=INK, lw=.8)
    low.set(xlabel="Hour", ylabel="Error, MW", xlim=(0, data["hour"].max()), xticks=np.arange(0, data["hour"].max() + 2, 24))
    top.grid(axis="x")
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
