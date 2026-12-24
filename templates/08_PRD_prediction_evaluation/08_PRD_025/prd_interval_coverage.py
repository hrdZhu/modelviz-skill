"""预测区间覆盖检验图

按样本排序展示预测区间覆盖情况及名义—实际覆盖率。

数据列（data/data.csv，示例为模拟数据）：actual, mean, sd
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(25)
    mu = rng.uniform(20, 80, 120)
    sigma = 2 + .06 * mu
    return pd.DataFrame({"actual": rng.normal(mu, sigma * 1.12), "mean": mu, "sd": sigma}).round(3)


def draw(data):
    level = .9
    z = stats.norm.ppf((1 + level) / 2)
    data = data.sort_values("mean").reset_index(drop=True)
    inside = ((data["actual"] - data["mean"]).abs() <= z * data["sd"]).to_numpy()
    fig, (ax, side) = canvas(f"{inside.mean():.0%} of outcomes fall in the {level:.0%} interval", f"Cases sorted by prediction; mean interval width {2 * z * data['sd'].mean():.1f}; right = reliability at every nominal level", (9, 4.5), ncols=2, width_ratios=[2, 1])
    x = data.index
    ax.vlines(x, data["mean"] - z * data["sd"], data["mean"] + z * data["sd"], color=np.where(inside, "#BCD0E1", "#EBB9AE"), lw=3.2)
    ax.plot(x, data["mean"], color=PALETTE[0], lw=1.4, label="Prediction")
    ax.scatter(x[inside], data["actual"][inside], s=12, color=INK, zorder=3, lw=0, label="Covered")
    ax.scatter(x[~inside], data["actual"][~inside], s=30, color=PALETTE[3], edgecolor="white", zorder=4, label="Missed")
    ax.set(xlabel="Case (sorted)", ylabel="Value", xlim=(-1, len(data)))
    ax.legend(loc="upper left")
    nominal = np.linspace(.05, .99, 40)
    real = [((data["actual"] - data["mean"]).abs() <= stats.norm.ppf((1 + p) / 2) * data["sd"]).mean() for p in nominal]
    side.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    side.fill_between(nominal, nominal, real, color=PALETTE[3], alpha=.18, lw=0)
    side.plot(nominal, real, color=PALETTE[3], lw=2.2)
    side.set(xlabel="Nominal coverage", ylabel="Observed coverage", aspect="equal", xlim=(0, 1), ylim=(0, 1))
    panel(side, "Reliability")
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
