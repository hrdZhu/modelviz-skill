"""多分布拟合比较图

用直方图叠加多个理论密度并用 AIC 比较拟合效果。

数据列（data/data.csv，示例为模拟数据）：wind_speed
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
    rng = np.random.default_rng(24)
    return pd.DataFrame({"wind_speed": (rng.weibull(2.1, 600) * 7.4).round(3)})


def draw(data):
    value = data.iloc[:, 0].dropna()
    value = value[value > 0].to_numpy()
    laws = {"Weibull": stats.weibull_min, "Gamma": stats.gamma, "Log-normal": stats.lognorm, "Rayleigh": stats.rayleigh}
    fit = {name: law.fit(value, floc=0) for name, law in laws.items()}
    aic = pd.Series({n: 2 * (len(p) - 1) - 2 * laws[n].logpdf(value, *p).sum() for n, p in fit.items()}).sort_values()
    fig, (left, right) = canvas(f"{aic.index[0]} gives the lowest AIC", f"Maximum-likelihood fits to {len(value)} observations", (8.2, 4.3), ncols=2, width_ratios=[1.8, 1])
    left.hist(value, 32, density=True, color="#DCE4EB", edgecolor="white")
    grid = np.linspace(.01, value.max(), 300)
    for i, name in enumerate(aic.index):
        left.plot(grid, laws[name].pdf(grid, *fit[name]), color=PALETTE[i], lw=2.8 if i == 0 else 1.4, ls="-" if i == 0 else "--", label=name)
    left.set(xlabel="Wind speed, m/s", ylabel="Density")
    left.legend()
    delta = aic - aic.iloc[0]
    right.hlines(range(len(aic)), 0, delta, color=PALETTE[:len(aic)], lw=3)
    right.scatter(delta, range(len(aic)), s=80, color=PALETTE[:len(aic)], zorder=3)
    for y, v in enumerate(delta):
        right.text(v + delta.max() * .06, y, f"{v:.1f}", va="center")
    right.set(yticks=range(len(aic)), yticklabels=aic.index, ylim=(len(aic) - .5, -.5), xlim=(-delta.max() * .04, delta.max() * 1.3), xlabel="ΔAIC")
    right.tick_params(axis="y", length=0, labelcolor=INK)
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
