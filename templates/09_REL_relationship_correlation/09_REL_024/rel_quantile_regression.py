"""分位数回归图

展示不同分位数下的回归线及系数随分位数的变化。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.linear_model import QuantileRegressor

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


def demo_data():
    rng = np.random.default_rng(24)
    x = rng.uniform(0, 10, 260)
    return pd.DataFrame({"x": x, "y": 4 + .8 * x + (.5 + .33 * x) * rng.normal(size=260)}).round(3)


def draw(data):
    x, y = data[["x"]].to_numpy(), data["y"].to_numpy()
    levels = np.arange(.1, .91, .1)
    slope = lambda q, i: QuantileRegressor(quantile=q, alpha=0).fit(x[i], y[i])
    every, rng = np.arange(len(y)), np.random.default_rng(0)
    fits = [slope(q, every) for q in levels]
    boot = np.array([[slope(q, i).coef_[0] for q in levels] for i in (rng.integers(0, len(y), len(y)) for _ in range(60))])
    ols = stats.linregress(x[:, 0], y)
    fig, (ax, side) = canvas("The effect is much stronger in the upper tail", "Left: fitted conditional quantiles; right: slope by quantile with 95% bootstrap band, against least squares", (8.8, 4.5), ncols=2)
    ax.scatter(x, y, s=14, color="#AEBBC6", lw=0)
    grid = np.linspace(x.min(), x.max(), 2)
    shade = SEQ(np.linspace(.3, 1, len(levels)))
    for q, f, c in zip(levels, fits, shade):
        v = f.predict(grid[:, None])
        ax.plot(grid, v, color=c, lw=2.4 if abs(q - .5) < .01 else 1.3)
        if round(q * 10) in (1, 5, 9):
            ax.text(grid[-1] + .15, v[-1], f"{q:.0%}", va="center", size=8.5)
    ax.set(xlabel="Predictor", ylabel="Response", xlim=(None, x.max() * 1.09))
    b = [f.coef_[0] for f in fits]
    side.fill_between(levels, *np.quantile(boot, [.025, .975], axis=0), color=PALETTE[0], alpha=.17, lw=0)
    side.plot(levels, b, color=PALETTE[0], marker="o", mec="white", ms=7)
    side.axhline(ols.slope, color=PALETTE[1], lw=1.8, ls="--")
    side.text(.1, ols.slope + .03, f"least squares {ols.slope:.2f}", color=PALETTE[1])
    side.axhline(0, color=INK, lw=.8)
    side.set(xlabel="Quantile", ylabel="Slope")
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
