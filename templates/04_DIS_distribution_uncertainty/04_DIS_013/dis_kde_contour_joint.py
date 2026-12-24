"""二维核密度等高线图

用概率质量等高线比较多组二维分布的重叠与中心。

数据列（data/data.csv，示例为模拟数据）：temperature, humidity, season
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
    rng = np.random.default_rng(13)
    a = rng.multivariate_normal((22, 60), ((9, -14), (-14, 80)), 220)
    b = rng.multivariate_normal((29, 48), ((7, 6), (6, 60)), 220)
    return pd.DataFrame(np.vstack([a, b]), columns=["temperature", "humidity"]).round(2).assign(season=["Spring"] * 220 + ["Summer"] * 220)


def draw(data):
    fig, ax = canvas("Summer is hotter and drier than spring", "Contours enclose 25, 50, 75 and 95% of the probability mass", (6.4, 5.4), mosaic="t.;hr", height_ratios=[1, 5], width_ratios=[5, 1])
    x, y = data["temperature"], data["humidity"]
    gx, gy = np.meshgrid(np.linspace(x.min() - 3, x.max() + 3, 120), np.linspace(y.min() - 8, y.max() + 8, 120))
    for i, (name, part) in enumerate(data.groupby("season", sort=False)):
        z = stats.gaussian_kde(part[["temperature", "humidity"]].T)([gx.ravel(), gy.ravel()]).reshape(gx.shape)
        flat = np.sort(z.ravel())[::-1]
        mass = flat.cumsum() / flat.sum()
        levels = [flat[np.searchsorted(mass, m)] for m in (.95, .75, .5, .25)]
        color = PALETTE[[2, 3][i % 2]]
        for k, level in enumerate(levels):
            ax["h"].contourf(gx, gy, z, levels=[level, z.max()], colors=[color], alpha=.14)
        ax["h"].contour(gx, gy, z, levels=levels, colors=[color], linewidths=1)
        ax["h"].scatter(part["temperature"].mean(), part["humidity"].mean(), marker="P", s=90, color=color, edgecolor="white", label=name, zorder=4)
        ax["t"].fill_between(gx[0], stats.gaussian_kde(part["temperature"])(gx[0]), color=color, alpha=.4, lw=0)
        ax["r"].fill_betweenx(gy[:, 0], stats.gaussian_kde(part["humidity"])(gy[:, 0]), color=color, alpha=.4, lw=0)
    ax["t"].sharex(ax["h"])
    ax["r"].sharey(ax["h"])
    ax["t"].axis("off")
    ax["r"].axis("off")
    ax["h"].set(xlabel="Temperature, °C", ylabel="Relative humidity, %")
    ax["h"].legend(title="Mean of season")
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
