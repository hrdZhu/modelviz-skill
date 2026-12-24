"""带有误差棒、颜色映射和线性回归线的散点图

用带误差棒、颜色映射和线性回归线的散点图展示两个趋势变量的关系。

数据列（data/data.csv，示例为模拟数据）：warming, warming_se, greening, greening_se, rain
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(6)
    x = rng.uniform(-.8, 1.6, 34)
    return pd.DataFrame({"warming": x, "warming_se": rng.uniform(.05, .16, 34), "greening": .6 + 1.7 * x + rng.normal(0, .5, 34), "greening_se": rng.uniform(.15, .5, 34), "rain": rng.uniform(250, 1700, 34)}).round(3)


def draw(data):
    x, y = data["warming"], data["greening"]
    fig, ax = canvas("", "Weighted fit with 95% band; whiskers = ± 1 s.e.; colour = annual precipitation", (6.8, 4.9))
    w = 1 / data["greening_se"] ** 2
    A = np.c_[np.ones(len(x)), x]
    cov = np.linalg.inv(A.T @ (A * w.to_numpy()[:, None]))
    beta = cov @ A.T @ (w * y)
    chi = (w * (y - A @ beta) ** 2).sum() / (len(x) - 2)
    grid = np.linspace(x.min() - .1, x.max() + .1, 100)
    G = np.c_[np.ones(100), grid]
    half = stats.t.ppf(.975, len(x) - 2) * np.sqrt(np.einsum("ij,jk,ik->i", G, cov * chi, G))
    ax.fill_between(grid, G @ beta - half, G @ beta + half, color="#DDE5EC", lw=0)
    ax.plot(grid, G @ beta, color=INK, lw=2)
    ax.errorbar(x, y, data["greening_se"], data["warming_se"], fmt="none", ecolor="#A9B4BE", elinewidth=1, zorder=1)
    dots = ax.scatter(x, y, c=data["rain"], cmap=SEQ, s=70, edgecolor="white", lw=.9, zorder=3)
    r, p = stats.pearsonr(x, y)
    ax.text(.03, .97, f"y = {beta[0]:.2f} + {beta[1]:.2f}x\nr = {r:.2f}, p = {p:.1e}, n = {len(x)}", transform=ax.transAxes, va="top")
    ax.axhline(0, color=HAIR, lw=1, zorder=0)
    ax.axvline(0, color=HAIR, lw=1, zorder=0)
    ax.set(xlabel="Warming trend, °C per decade", ylabel="Greening trend, % per decade")
    fig.texts[0].set_text(f"Each extra degree of warming goes with {beta[1]:.1f}% more greening")
    scale_bar(fig, dots, ax, "Precipitation, mm")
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
