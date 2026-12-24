"""个体条件期望曲线 ICE

用居中的个体条件期望曲线揭示平均效应掩盖的异质性。

数据列（data/data.csv，示例为模拟数据）：Nitrogen, kg/ha, Soil moisture, Temperature, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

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
    rng = np.random.default_rng(16)
    X = np.c_[rng.uniform(0, 200, 260), rng.uniform(0, 1, 260), rng.uniform(5, 30, 260)]
    y = np.where(X[:, 1] > .5, 1, -.25) * 4 * (1 - np.exp(-X[:, 0] / 60)) + .1 * X[:, 2] + rng.normal(0, .3, 260)
    return pd.DataFrame(X, columns=["Nitrogen, kg/ha", "Soil moisture", "Temperature"]).assign(target=y).round(3)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(n_estimators=180, random_state=0).fit(X.to_numpy(), y)
    grid = np.linspace(X.iloc[:, 0].min(), X.iloc[:, 0].max(), 45)
    Z = np.repeat(X.to_numpy()[None], 45, 0)
    Z[:, :, 0] = grid[:, None]
    ice = model.predict(Z.reshape(-1, X.shape[1])).reshape(45, -1)
    ice -= ice[0]
    rho = [abs(stats.spearmanr(X.iloc[:, k], ice[-1])[0]) for k in range(1, X.shape[1])]
    split = X.columns[1 + int(np.argmax(rho))]
    high = (X[split] > X[split].median()).to_numpy()
    fig, ax = canvas(f"The response to nitrogen depends on {split.lower()}", "Centred ICE curves, one per field; thick lines = group means; black = overall partial dependence", (7.2, 4.8))
    ax.add_collection(LineCollection([np.c_[grid, c] for c in ice.T], colors=[PALETTE[0] if h else PALETTE[1] for h in high], lw=.6, alpha=.28))
    for part, color, text in ((high, PALETTE[0], f"high {split.lower()}"), (~high, PALETTE[1], f"low {split.lower()}")):
        mean = ice[:, part].mean(1)
        ax.plot(grid, mean, color="white", lw=5)
        ax.plot(grid, mean, color=color, lw=3, label=f"{text}  {mean[-1]:+.1f}")
    ax.plot(grid, ice.mean(1), color=INK, lw=2, ls="--", label=f"average  {ice[-1].mean():+.1f}")
    ax.axhline(0, color=MUTED, lw=.8)
    ax.plot(X.iloc[:, 0], np.full(len(X), 0), "|", color=INK, ms=6, alpha=.3, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set(xlabel=X.columns[0], ylabel="Change in prediction from the lowest dose", xlim=(grid[0], grid[-1]), ylim=(ice.min() - .3, ice.max() + .3))
    ax.legend(loc="upper left")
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
