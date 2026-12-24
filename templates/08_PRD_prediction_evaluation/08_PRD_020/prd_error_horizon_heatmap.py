"""预测步长误差热图

用热图展示多个模型在不同预测步长上的误差及最优模型。

数据列（data/data.csv，示例为模拟数据）：model, horizon, rmse
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    h = np.array([1, 3, 6, 12, 24, 48, 72])
    rng = np.random.default_rng(20)
    base = {"Persistence": 2 + 5.2 * np.log1p(h), "ARIMA": 2.2 + 3.8 * np.log1p(h), "Forest": 4 + 2.6 * np.log1p(h), "LSTM": 4.4 + 1.95 * np.log1p(h), "Transformer": 5.6 + 1.5 * np.log1p(h)}
    return pd.DataFrame([[m, k, v] for m, s in base.items() for k, v in zip(h, s + rng.normal(0, .2, 7))], columns=["model", "horizon", "rmse"]).round(3)


def draw(data):
    wide = data.pivot(index="model", columns="horizon", values="rmse").loc[data["model"].unique()]
    skill = 1 - wide / wide.iloc[0]
    fig, ax = canvas("The best model depends on the forecast horizon", f"Cell = RMSE; shade = improvement over {wide.index[0].lower()}; ring = best model at that horizon", (7.4, 4.4))
    mesh = ax.imshow(skill, cmap=DIV, vmin=-.6, vmax=.6, aspect="auto")
    winner = wide.to_numpy().argmin(0)
    for (i, j), v in np.ndenumerate(wide.to_numpy()):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", weight="bold" if winner[j] == i else "normal", color=ink_on(DIV(np.clip(skill.iloc[i, j] / 1.2 + .5, 0, 1))))
        if winner[j] == i:
            ax.add_patch(FancyBboxPatch((j - .4, i - .36), .8, .72, boxstyle="round,pad=0,rounding_size=.12", fill=False, ec=PALETTE[1], lw=2.6))
    ax.set(xticks=range(wide.shape[1]), xticklabels=[f"+{h} h" for h in wide.columns], yticks=range(len(wide)), yticklabels=wide.index, xlabel="Forecast horizon")
    ax.set_xticks(np.arange(wide.shape[1] - 1) + .5, minor=True)
    ax.set_yticks(np.arange(len(wide) - 1) + .5, minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="both", length=0, labelcolor=INK)
    ax.spines[:].set_visible(False)
    scale_bar(fig, mesh, ax, "Skill score", shrink=.9)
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
